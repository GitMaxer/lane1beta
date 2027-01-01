"""HMT11 controlled temporal contracts and actual small Flat experiment."""
from collections import Counter
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from ziwago.core import event_aligned_harmonic_reachability as r
from test_precision_harmonic_morphogenesis import fixture

s,a,h,t,d=r.s,r.a,r.h,r.t,r.d


def controlled(kind="advance",*,seed=42,scale=.03):
    """Known synthetic time law: base event at 3, high plus event at 2.

    Not a model of actual cortical learning. Exact FP32 arithmetic,
    precommitted HMT2/HMT10 direction, full explicit fixture vocabulary.
    """
    z,bank=fixture(seed,scale);b=z.boundary(10,token=40)
    plan=r.propose(z.r,bank,b)
    if plan.status!="ready":return z,bank,b,plan,None
    plane=plan.precision.selected;zone=plane.action.zone;other=(zone+1)%len(z.r.zones)
    windows=[]
    for horizon in plan.policy.horizons:
        samples=[];telemetry=[]
        for i,fraction in enumerate(plane.levels):
            action=t.scaled_action(z.r,plane.action,fraction)
            arms=[];traces=[]
            for arm,sign in enumerate((0,0,1,-1)):
                cue=(b.initial.cue.astype(np.float32)+sign*action.native_delta.astype(np.float32)).astype(np.float64)
                frames=[];diag=[]
                plus_advance=(arm==2 and i>=1 and kind not in ("natural","silent","logit_only"))
                t0=2 if plus_advance else 3
                if kind=="reverse" and arm==3 and i>=1:t0=2
                if kind=="silent":t0=99
                if kind=="debt" and plus_advance:t0=2
                for k in range(1,horizon+1):
                    tick=b.post.tick+k;tags=np.full(8,-2,int);counts=np.zeros(8,int)
                    if k==t0:
                        tags[0]=zone;counts[zone]=1
                    if kind=="debt" and k==3 and not plus_advance:
                        tags[1]=zone;counts[zone]+=1
                    if kind=="nonlocal" and plus_advance and k==2:
                        tags[1]=other;counts[other]=1
                    raw_pools=np.tile(np.array([1.,0.,0.],dtype=np.float32),(8,1))
                    if kind=="chemistry" and k>=2 and arm==2:raw_pools[zone,0]=.01
                    chem=r.ChemicalFrame(tick,"awake",(("ach",1.),("ne",1.),("da",.5),("ht",.3)),
                                         raw_pools,(),True)
                    observed=h._digest("controlled-physical",tick,counts,tags,cue)
                    if kind=="prefix" and horizon==8 and k==1 and arm==2:observed="different-prefix"
                    if kind=="sham" and arm==1:observed="bad-sham"
                    frame=h.EventFrame(tick,tuple(sorted((zone,other))),counts,tags,
                         np.ones(8),"awake",chem.identity,observed)
                    cmps=[]
                    for q in frame.active_zones:
                        if horizon==1:cmp=r.Comparator(q,tick,"missing")
                        else:
                            vals=(1,0,0,0,0) if counts[q] else (1,1,0,0,0)
                            cmp=r.Comparator(q,tick,"observed",vals)
                        if kind=="stale_comparator" and k==1 and arm==2:
                            cmp=replace(cmp,tick=tick-1)
                        cmps.append(cmp)
                    frames.append(frame);diag.append(r.TickEvidence(frame.identity,chem,tuple(cmps)))
                scores=np.full(len(b.vocabulary),-3.);scores[:3]=(.1,.2,-1.)
                if plus_advance and horizon>=2:scores[0]+=.3
                # A numerical logit jump unaccompanied by a local event must
                # not establish temporal credit.
                if kind=="logit_only" and arm==2 and i>=1 and horizon>=2:
                    scores[0]+=.3
                end=h._digest("fixture-end",horizon,cue,tuple(v.identity for v in frames),scores)
                arms.append(h.Arm("common-start",end,b.anchor,cue,b.vocabulary,scores,tuple(frames)))
                traces.append(tuple(diag))
            pr=h.Probe("synthetic",z.r.identity,action.identity,b.anchor,b.post.tick,*arms)
            samples.append(t.AmplitudeSample(fraction,pr));telemetry.append(tuple(traces))
        sw=t.Sweep("synthetic",plane.action,b.post,float(np.linalg.norm(b.initial.cue)),b.anchor,tuple(samples),"ready")
        windows.append(r.Window(horizon,sw,tuple(telemetry)))
    obs=r.Observation(plan.identity,"synthetic",tuple(windows))
    return z,bank,b,plan,obs


class ReachabilityTests(unittest.TestCase):
    def test_temporal_advance_not_existing_engram(self):
        z,bank,b,plan,obs=controlled()
        ev=r.assess(z.r,bank,b,plan,obs)
        self.assertTrue(ev.prefix_exact)
        self.assertEqual(ev.status,"temporal_hypothesis_only")
        self.assertEqual(plan.physical_ticks,156)
        self.assertEqual(len(bank.skills),0)
        self.assertTrue(all(v.status=="no_zonal_reachability" for v in ev.timing[0]))
        self.assertEqual(ev.timing[1][0].status,"natural_recovery_no_timing_effect")
        for q in ev.timing[1][1:]:
            self.assertEqual(q.first_local,(3,3,2,3))
            self.assertEqual(q.advances,((0,2,3),))
            self.assertEqual(q.observed_prefix_credit,1)
        pos=[o for o in ev.objectives if o.status=="bracketed_temporal_hypothesis"]
        self.assertEqual([(o.horizon,o.target) for o in pos],[(4,10),(8,10)])
        self.assertTrue(all(o.hmt4_status!="bracketed_threshold" for o in pos))
        self.assertEqual(pos[0].bracket,plan.precision.selected.levels)

    def test_natural_recovery_and_silence_are_not_credit(self):
        for kind,expected in (("natural","natural_recovery_no_timing_effect"),
                              ("silent","no_zonal_reachability"),
                              ("logit_only","natural_recovery_no_timing_effect"),
                              ("reverse","reverse_event_boundary"),
                              ("nonlocal","nonlocal_spike_boundary"),
                              ("debt","local_temporal_retention_refused"),
                              ("chemistry","in_window_chemistry_refused")):
            with self.subTest(kind=kind):
                z,bank,b,plan,obs=controlled(kind)
                ev=r.assess(z.r,bank,b,plan,obs)
                self.assertEqual(ev.status,"no_qualified_temporal_hypothesis")
                self.assertEqual(ev.timing[-1][1].status,expected)

    def test_prefix_and_sham_and_telemetry_controls(self):
        z,bank,b,plan,obs=controlled("prefix")
        ev=r.assess(z.r,bank,b,plan,obs)
        self.assertEqual(ev.status,"cross_horizon_prefix_mismatch")
        self.assertEqual(ev.objectives,())
        for kind in ("sham","stale_comparator"):
            z,bank,b,plan,obs=controlled(kind)
            with self.assertRaises(ValueError):r.assess(z.r,bank,b,plan,obs)
        z,bank,b,plan,obs=controlled()
        with self.assertRaisesRegex(ValueError,"complete same-origin"):
            r.assess(z.r,bank,b,plan,replace(obs,windows=obs.windows[:-1]))

    def test_whole_schedule_budget_and_diagnostics(self):
        z,bank=fixture(scale=.03);b=z.boundary(10)
        self.assertEqual(r.propose(z.r,bank,b,policy=r.Policy(max_work_ticks=155)).status,"work_budget_refused")
        self.assertEqual(r.propose(z.r,bank,b,policy=r.Policy(max_integrated_relative_norm=.001)).status,"integrated_norm_refused")
        z,bank,b,plan,obs=controlled()
        e=r.assess(z.r,bank,b,plan,obs)
        self.assertEqual(e.timing[0][0].base_diagnostics,("missing_comparator",))
        self.assertEqual(e.timing[1][0].base_diagnostics,("refractory_expiry_candidate","refractory_expiry_candidate",
                                                        "delivered","refractory_expiry_candidate"))


def native_campaign(*,full=False,raw=False):
    """Exact actual HMT10 physical owner setup and predeclared source schedule.

    Two controlled roles (3,97), first three eligible boundaries per role.
    No successful physical response can decide which horizon or case to run.
    """
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.organism import harmonic_native_probe as n
    from ziwago.organism import harmonic_skill_probe as skill
    from ziwago.organism import harmonic_reachability_probe as probe
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

    torch.set_num_threads(1)
    out=[];raw_groups=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"vocab.json").write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (root/"merges.txt").write_text("#version: 0.2\n")
        for rotation in ((3,97) if full else (3,)):
            torch.manual_seed(19)
            core=tiny_core()
            core.vsa_encoder=CompositionalVSABPEEncoder(str(root/"vocab.json"),str(root/"merges.txt"),n_base=9)
            core._vec64_cache={};core.spiking_language_loop.ensure_tokens(list(range(9)))
            core.eos_token_id=8;core.life.cfg.ticks_per_token=1
            receiver=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id=f"small-flat-role-{rotation}",
                                       module_to_zone=(0,1)*4)
            table=core.vsa_encoder.compile_harmonic_microzones(list(range(8)))
            def pair(label,bins):
                return a.h.PairBatch(tuple(f"{label}-{i}" for i in range(len(bins))),
                         bins,a.h.shift_bins(bins,np.full(8,rotation)),np.ones(bins.shape[:2],bool))
            law=a.qualify_role_transport(a.RolePairEvidence(receiver.owner,(0,)*4,pair("fit",table.bins[:4])),
                                         a.RolePairEvidence(receiver.owner,(0,)*4,pair("held",table.bins[4:])))
            def ch():return a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
            start=ch().tick;state=a.initial_resonance(receiver.geometry,ch());bank=s.initial_bank(receiver,tick=start)
            modules=tuple(range(h.M))
            def advance(source,initial):
                nonlocal state
                pre=ch();cue=core.vsa_encoder.project_token_to_cortex(source).float()
                out=core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,
                    dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
                b=skill.capture_boundary(core,receiver,state,pre,out.zone_event_frames[-1],source,initial,law,modules,
                                         disposable=True)
                state,_=s.boundary_state(receiver,b)
                return b
            for i in range(8):advance(i%8,(i+1)%8)
            forms=[(i%8,(i*3+1+i//8)%8) for i in range(24 if full else 3)]
            records=[];raw_rows=[];launched=0;physical=0
            stats={str(v):Counter() for v in r.Policy().horizons}
            budget=3 if full else 1
            for source,initial in forms:
                b=advance(source,initial)
                anchor=capture_native_checkpoint(core)
                plan=r.propose(receiver,bank,b)
                row=dict(tick=b.post.tick,form=[source,initial],preflight=plan.status,
                         integrated_relative_norm=plan.integrated_norm,
                         address=None if plan.precision.selected is None else list(plan.precision.selected.address),
                         levels=[] if plan.precision.selected is None else list(plan.precision.selected.levels),
                         status=plan.status,physical_ticks=0)
                obs=None;ev=None
                if plan.status=="ready":
                    if launched>=budget:row["status"]="predeclared_campaign_budget"
                    else:
                        launched+=1
                        status,actual,obs=probe.collect(core,receiver,bank,b,disposable=True)
                        assert actual.identity==plan.identity
                        row["status"]=status
                        if obs is not None:
                            ev=r.assess(receiver,bank,b,plan,obs);physical+=plan.physical_ticks
                            row.update(physical_ticks=plan.physical_ticks,evaluation=ev.status,
                                       prefix_exact=ev.prefix_exact,timing=t._json_data(ev.timing),
                                       objectives=t._json_data(ev.objectives))
                            for win,timing in zip(obs.windows,ev.timing):
                                counts=stats[str(win.horizon)];counts["sweeps"]+=1
                                for sample,tm,telemetry in zip(win.sweep.samples,timing,win.telemetry):
                                    counts["levels"]+=1;counts["timing:"+tm.status]+=1
                                    counts["base_reaches_any"]+=int(tm.first_any[0] is not None)
                                    counts["plus_reaches_any"]+=int(tm.first_any[2] is not None)
                                    counts["base_reaches_local"]+=int(tm.first_local[0] is not None)
                                    counts["plus_reaches_local"]+=int(tm.first_local[2] is not None)
                                    counts["logits_changed"]+=int(tm.max_logit_difference>0)
                                    counts["winner_changed"]+=int(tm.winners[2]!=tm.winners[0])
                                    counts["winner:"+''.join(chr(97+i) if i!=8 else "E" for i in tm.winners)]+=1
                                    for arm,trace in zip(r._arms(sample.probe),telemetry):
                                        for f,diag in zip(arm.frames,trace):
                                            counts["frames"]+=1
                                            counts["any_zonal_delivery_frames"]+=int(np.any(f.final_source>=0))
                                            counts["recurrence_only_frames"]+=int(np.all(f.final_source==-2))
                                            counts["zero_zonal_spike_frames"]+=int(not np.any(f.zone_spikes))
                                            counts["diagnostic:"+diag.diagnose(f,plan.precision.selected.action.zone)]+=1
                                for objective in ev.objectives:
                                    if objective.horizon==win.horizon:
                                        counts["objective:"+objective.status]+=1
                                        counts["hmt4:"+objective.hmt4_status]+=1
                assert anchor==capture_native_checkpoint(core)
                records.append(row)
                if raw:raw_rows.append(dict(boundary=t._json_data(b),plan=t._json_data(plan),
                    observation=t._json_data(obs),evaluation=t._json_data(ev)))
            out.append(dict(rotation=rotation,controlled_role_prior=True,attempts=records,
                source_ticks=ch().tick-start,physical_ticks=physical,observed_boundaries=sum(v["status"]=="observed" for v in records),
                preflight_ready=sum(v["preflight"]=="ready" for v in records),launched=launched,
                prefix_exact=sum(v.get("prefix_exact",False) for v in records),
                temporal_hypotheses=sum(v.get("evaluation")=="temporal_hypothesis_only" for v in records),
                qualified_skills=0,horizons={k:dict(v) for k,v in stats.items()},rollback=True))
            if raw:raw_groups.append(dict(rotation=rotation,records=raw_rows))
    result=dict(origin="native",organism="actual tiny CPU Flat 2x32, real VSA projection",
                vocabulary=list(range(9)),campaigns=out,production_enabled=False,
                true_linguistic_role_acquired=False,protocol="sustained fixed cue; one SLL decision per horizon",
                fixed_horizons=list(r.Policy().horizons),max_launches_per_role=3 if full else 1)
    if raw:result["raw_records"]=raw_groups
    return result


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeReachabilityTests(unittest.TestCase):
    def test_actual_fixed_dwell_bridge(self):
        q=native_campaign()["campaigns"][0]
        self.assertTrue(q["rollback"])
        self.assertEqual(len(q["attempts"]),3)
        self.assertLessEqual(q["physical_ticks"],r.Policy().max_work_ticks)
        self.assertEqual(q["qualified_skills"],0)
        self.assertGreaterEqual(q["observed_boundaries"],1)
        self.assertEqual(q["prefix_exact"],q["observed_boundaries"])


if __name__=="__main__":unittest.main()
