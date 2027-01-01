"""Synthetic adversarial amplitude contracts and bounded actual CPU Flat experiment."""
from collections import Counter
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from ziwago.core import event_conditioned_graded_resonance as g
from test_precision_harmonic_morphogenesis import fixture

r,s,a,h,t,d=g.r,g.s,g.a,g.h,g.t,g.d


def controlled(kind="positive",*,seed=42,scale=.03,b=None,z=None,bank=None,lock=None,target=10):
    """Explicit synthetic law; never mix its evidence with actual Flat."""
    if z is None:z,bank=fixture(seed,scale)
    if b is None:b=z.boundary(10,token=40)
    plan=g.propose(z.r,bank,b,lock=lock)
    assert plan.status=="ready",plan.status
    zone=plan.plane.action.zone;other=(zone+1)%8;phases=[]
    event_ticks=(2,5) if kind=="phase_miss" else (3,6)
    for phase,pulses in enumerate(g.PULSES):
        levels=[]
        for ii,f in enumerate(plan.plane.levels):
            q=t.scaled_action(z.r,plan.plane.action,f);arms=[]
            for i,sign in enumerate((0,0,1,-1)):
                base=b.initial.cue.astype(np.float32)
                varied=base+sign*q.native_delta.astype(np.float32)
                sent=np.stack([varied if k in pulses else base for k in range(1,g.HORIZON+1)])
                fs=[];raw=[]
                for k in range(1,g.HORIZON+1):
                    tags=np.full(b.frame.final_source.shape,-2,dtype=np.int64)
                    values=np.ones(tags.shape,dtype=np.float32)
                    sp=np.zeros((8,1,len(tags)),dtype=np.float32)
                    signed=sign if k>=pulses[0] else 0
                    if k in event_ticks:
                        if kind!="silent":tags[:2]=zone;sp[zone,0,0]=1
                        tags[2]=other;sp[other,0,0]=1
                        strength=(.02 if phase else .004)*f
                        if kind=="phase_null":strength=.004*f
                        if kind=="logit_only":strength=0.
                        if kind=="incoherent" and ii==2:strength=-strength
                        if kind=="spike_pattern" and phase and signed==1:sp[zone,0,0]=0;sp[zone,0,1]=1
                        if kind=="source_switch" and phase and signed==1:tags[0]=other
                        values[:2]+=signed*strength
                        values[2]+=signed*strength*(4 if kind=="nonlocal" else .1)
                        if kind=="even":values[:2]+=abs(signed)*strength
                    elif kind=="pre_event" and k==2 and phase==0:values+=sign*.02*f
                    elif kind=="pre_event" and k==2 and phase==1:
                        # Proper prefix validation rejects pre-pulse physical changes.
                        values+=sign*.02*f
                    elif k>event_ticks[0] and kind!="logit_only":values+=signed*.0001*f
                    # Both phase baseline signatures must match exactly.
                    pools=np.tile(np.array([1.,0.,0.],dtype=np.float32),(8,1))
                    if kind=="chemistry" and k in pulses and sign==1 and phase:pools[zone,0]=.01
                    chem=r.ChemicalFrame(b.post.tick+k,"awake",(("ach",1.),("ne",1.),("da",.5)),pools,(),True)
                    weights=np.ones(8,dtype=np.float32)/8
                    router=sent[k-1:k].copy()
                    if kind=="prefix" and k==2 and phase and i==2:router[0,0]+=.001
                    if kind=="sham" and i==1:router[0,0]+=.001
                    obs_sha=h._digest(sp,weights,tags[None,:],values[None,:],router,chem.identity)
                    counts=np.count_nonzero(sp,axis=(1,2))
                    frame=h.EventFrame(b.post.tick+k,tuple(range(8)),counts,tags,values,"awake",chem.identity,obs_sha)
                    telemetry=r.TickEvidence(frame.identity,chem,tuple(r.Comparator(j,frame.tick,"observed",(int(counts[j]),0,0,0,0)) for j in range(8)))
                    raw.append(g.PhysicalTick(telemetry,sp,weights,router,tuple(v.dtype.str for v in (sp,weights,router,tags,values))))
                    fs.append(frame)
                scores=np.full(len(b.vocabulary),-3.);pos=b.vocabulary.index(target);rival=1 if pos!=1 else 0
                scores[pos]=.2;scores[rival]=.1
                gain=(.015 if phase else .001)*f
                if kind=="phase_null":gain=.001*f
                if kind=="small_score":gain=1e-6*f
                if kind=="reverse":gain=-gain
                if kind=="protected":gain=0.
                if kind=="protected_loss" and phase and sign==1:gain=-.15
                scores[pos]+=sign*gain
                end=h._digest("controlled-end",[v.identity for v in fs],scores)
                arms.append(g.PulseArm(h.Arm("common-start",end,b.anchor,base,b.vocabulary,scores,tuple(fs)),sent,tuple(raw)))
            levels.append(g.Level(f,tuple(arms)))
        phases.append(g.Phase(pulses,tuple(levels)))
    return z,bank,b,plan,g.Observation(plan.identity,"synthetic",tuple(phases))


class GradedTests(unittest.TestCase):
    def test_equal_dose_phase_specific_graded_response(self):
        z,bank,b,plan,obs=controlled()
        ev=g.assess(z.r,bank,b,plan,obs,target=10)
        self.assertEqual(ev.status,"phase_graded_hypothesis")
        self.assertEqual(plan.work_ticks,192)
        self.assertTrue(all(c.status=="phase_graded_credit" for c in ev.contrasts))
        for c in ev.contrasts:
            self.assertEqual(c.early.dose,c.aligned.dose)
            self.assertEqual(c.early.pulse_event_ticks,())
            self.assertEqual(c.aligned.pulse_event_ticks,(3,6))
            self.assertAlmostEqual(c.local_phase_ratio,5,places=3)
            self.assertGreater(c.aligned.local_zonal_energy,.98)
            self.assertGreater(c.aligned_readout.gain,plan.threshold.min_gain)
        self.assertEqual(len(bank.skills),0)

    def test_negative_controls(self):
        for kind,status in (("nonlocal","nonlocal_zonal_amplitude"),("spike_pattern","event_topology_changed"),
                            ("source_switch","event_topology_changed"),("silent","phase_prediction_miss"),
                            ("phase_miss","phase_prediction_miss"),("phase_null","no_amplitude_phase_advantage"),
                            ("logit_only","local_amplitude_below_floor"),("even","amplitude_curvature"),
                            ("chemistry","pulse_chemistry_refused"),("small_score","insufficient_directional_gain"),
                            ("reverse","insufficient_directional_gain"),("incoherent","phase_graded_credit")):
            with self.subTest(kind=kind):
                z,bank,b,plan,obs=controlled(kind)
                ev=g.assess(z.r,bank,b,plan,obs,target=10)
                self.assertEqual(ev.status,"no_qualified_graded_hypothesis")
                self.assertEqual(ev.contrasts[-1].status,status)
                if kind=="incoherent":self.assertLess(ev.coherence[-1][0],-.99)

    def test_schedule_integrity_and_raw_spike_provenance(self):
        for kind in ("sham","prefix","pre_event"):
            z,bank,b,plan,obs=controlled(kind)
            with self.assertRaises(ValueError):g.assess(z.r,bank,b,plan,obs,target=10)
        z,bank,b,plan,obs=controlled();p=obs.phases[0];l=p.levels[0];arm=l.arms[2]
        wrong=arm.sent.copy();wrong[1]=wrong[0]
        bad=replace(arm,sent=wrong)
        def alter(w):return replace(obs,phases=(replace(p,levels=(replace(l,arms=l.arms[:2]+(w,l.arms[3])),)+p.levels[1:]),obs.phases[1]))
        with self.assertRaisesRegex(ValueError,"off-schedule"):g.assess(z.r,bank,b,plan,alter(bad),target=10)
        bits=arm.physical[2].spikes.copy();zone=plan.plane.action.zone;bits[zone,0,0]=0;bits[zone,0,1]=1
        raw=replace(arm.physical[2],spikes=bits);bad=replace(arm,physical=arm.physical[:2]+(raw,)+arm.physical[3:])
        with self.assertRaisesRegex(ValueError,"digest mismatch"):g.assess(z.r,bank,b,plan,alter(bad),target=10)
        with self.assertRaises(ValueError):g.assess(z.r,bank,b,plan,replace(obs,phases=obs.phases[:1]),target=10)

    def test_locked_ladder_and_budgets(self):
        z,bank,b,plan,obs=controlled()
        self.assertEqual(g.propose(z.r,bank,b,policy=g.Policy(max_work_ticks=191)).status,"work_budget_refused")
        self.assertEqual(g.propose(z.r,bank,b,policy=g.Policy(max_integrated_relative_norm=.00001)).status,"integrated_norm_refused")
        lock=g.Lock(plan.plane.address,plan.plane.levels)
        self.assertEqual(g.propose(z.r,bank,b,lock=lock).plane.levels,lock.levels)
        self.assertEqual(g.propose(z.r,bank,b,lock=g.Lock((0,0),lock.levels)).status,"no_complete_locked_ladder")
        with self.assertRaises(ValueError):g.assess(z.r,bank,b,replace(plan,lock=lock),obs,target=10)

    def test_independent_panels_and_retention(self):
        z,bank,b,plan,obs=controlled();dis=g.Case(b,plan,obs,10);lock=g.Lock(plan.plane.address,plan.plane.levels)
        rows=[]
        for i in range(7):
            b2=z.boundary(20+i*10,token=41+i)
            kind="protected" if i in (4,5) else "positive";target=11 if i in (4,5) else 10
            _,_,_,p2,o2=controlled(kind,z=z,bank=bank,b=b2,lock=lock,target=target)
            rows.append(g.Case(b2,p2,o2,target))
        self.assertEqual(g.qualify_panel(z.r,bank,dis,rows[:2],rows[2:4],rows[4:6],rows[6]),"independently_confirmed_graded_credit_only")
        self.assertEqual(g.qualify_panel(z.r,bank,dis,rows[:1],rows[2:4],rows[4:6],rows[6]),"insufficient_independent_panels")
        self.assertEqual(g.qualify_panel(z.r,bank,dis,(dis,rows[1]),rows[2:4],rows[4:6],rows[6]),"reused_or_overlapping_panels")
        bad=rows[4];_,_,_,p2,o2=controlled("protected_loss",z=z,bank=bank,b=bad.boundary,lock=lock,target=11)
        self.assertEqual(g.qualify_panel(z.r,bank,dis,rows[:2],rows[2:4],(g.Case(bad.boundary,p2,o2,11),rows[5]),rows[6]),"protected_refused")
        self.assertEqual(len(bank.skills),0)


def native_campaign(*,full=False,raw=False):
    """Registered target h=7 from HMT11, no labels in physical probe.

    Full run excludes the first three ready boundaries per role used by HMT11.
    Uses the same controlled role laws and fixture model seed, so new source
    observations are NOT independent model/semantic generalization. Register
    the lock at the first new ready boundary, *before* scores. Record locked
    preflights at later boundaries, never count an unlocked plan as confirmation.
    """
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.organism import harmonic_native_probe as n
    from ziwago.organism import harmonic_skill_probe as skill
    from ziwago.organism import harmonic_graded_probe as probe
    from ziwago.organism import harmonic_reachability_probe as reach
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

    torch.set_num_threads(1);result=[];raw_groups=[];target=7
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"vocab.json").write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (root/"merges.txt").write_text("#version: 0.2\n")
        for rotation in ((3,97) if full else (3,)):
            torch.manual_seed(19);core=tiny_core()
            core.vsa_encoder=CompositionalVSABPEEncoder(str(root/"vocab.json"),str(root/"merges.txt"),n_base=9)
            core._vec64_cache={};core.spiking_language_loop.ensure_tokens(list(range(9)))
            core.eos_token_id=8;core.life.cfg.ticks_per_token=1
            receiver=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id=f"small-flat-role-{rotation}",module_to_zone=(0,1)*4)
            table=core.vsa_encoder.compile_harmonic_microzones(list(range(8)))
            def pair(label,bins):
                return a.h.PairBatch(tuple(f"{label}-{i}" for i in range(len(bins))),bins,
                    a.h.shift_bins(bins,np.full(8,rotation)),np.ones(bins.shape[:2],bool))
            law=a.qualify_role_transport(a.RolePairEvidence(receiver.owner,(0,)*4,pair("fit",table.bins[:4])),
                                        a.RolePairEvidence(receiver.owner,(0,)*4,pair("held",table.bins[4:])))
            def ch():return a.capture_native_chemistry(core.chemistry,receiver.zones,owner_id=receiver.owner)
            start=ch().tick;state=a.initial_resonance(receiver.geometry,ch());bank=s.initial_bank(receiver,tick=start)
            modules=tuple(range(h.M));records=[];raw_rows=[];stats=Counter();locked_stats=Counter()
            ready=launched=work=control_ticks=0;lock=None;lock_tick=None;equivalence=None;hypotheses=0;locked_observed=0
            def advance(source,initial):
                nonlocal state
                pre=ch();cue=core.vsa_encoder.project_token_to_cortex(source).float()
                out=core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,
                    dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
                b=skill.capture_boundary(core,receiver,state,pre,out.zone_event_frames[-1],source,initial,law,modules,disposable=True)
                state,_=s.boundary_state(receiver,b)
                return b
            for i in range(8):advance(i%8,(i+1)%8)
            forms=[(i%8,(i*3+1+i//8)%8) for i in range(24 if full else 3)]
            for source,initial in forms:
                b=advance(source,initial);anchor=capture_native_checkpoint(core)
                plan=g.propose(receiver,bank,b);preflight=plan.status;obs=None;ev=None;locked=None
                if preflight=="ready":ready+=1
                row=dict(tick=b.post.tick,form=[source,initial],preflight=preflight,status=preflight,work_ticks=0)
                if lock is not None:
                    locked=g.propose(receiver,bank,b,lock=lock)
                    lock_status=("overlapping_clock" if b.post.tick<=lock_tick+g.HORIZON else locked.status)
                    row["locked_preflight"]=lock_status;locked_stats[lock_status]+=1
                if preflight=="ready" or (locked is not None and row["locked_preflight"]=="ready"):
                    if full and ready<=3 and lock is None:row["status"]="excluded_hmt11_source"
                    elif launched>=(3 if full else 1):row["status"]="predeclared_campaign_budget"
                    else:
                        # Commit address at the first new boundary without scores.
                        if lock is None:lock=g.Lock(plan.plane.address,plan.plane.levels);lock_tick=b.post.tick
                        elif locked is not None and row["locked_preflight"]=="ready":plan=locked
                        launched+=1
                        status,actual,obs=probe.collect(core,receiver,bank,b,disposable=True,lock=plan.lock)
                        assert actual.identity==plan.identity
                        row["status"]=status
                        if obs is not None:
                            ev=g.assess(receiver,bank,b,plan,obs,target=target);work+=plan.work_ticks
                            row.update(work_ticks=plan.work_ticks,address=list(plan.plane.address),levels=list(plan.plane.levels),
                                locked=plan.lock is not None,evaluation=ev.status,contrasts=t._json_data(ev.contrasts),coherence=t._json_data(ev.coherence))
                            hypotheses+=int(ev.status=="phase_graded_hypothesis");locked_observed+=int(plan.lock is not None)
                            for c in ev.contrasts:
                                stats["levels"]+=1;stats["contrast:"+c.status]+=1
                                for side,m in (("early",c.early),("aligned",c.aligned)):
                                    stats[side+":topology_exact"]+=int(m.topology_exact)
                                    stats[side+":chemistry_ok"]+=int(m.chemistry_ok)
                                    stats[side+":local_event"]+=int(bool(m.event_ticks))
                                    stats[side+":local_nonzero"]+=int(m.local_odd_norm>0)
                                    stats[side+":graded_local_response"]+=int(m.status=="graded_local_response")
                                    stats[side+":logits_changed"]+=int(m.logit_delta>0)
                                    stats[side+":winner_changed"]+=int(m.winners[2]!=m.winners[0])
                                    stats[side+":winner:"+''.join(chr(97+i) if i!=8 else "E" for i in m.winners)]+=1
                                stats["matched_phase_events"]+=int(c.early.pulse_event_ticks==() and c.aligned.pulse_event_ticks==g.PULSES[1])
                                stats["phase_amplitude_advantage"]+=int(c.aligned.local_per_dose>=g.MIN_PHASE_RATIO*c.early.local_per_dose and c.aligned.local_odd_norm>0)
                                stats["aligned_readout_qualified"]+=int(c.aligned_readout.status=="qualified_readout")
                            if equivalence is None:
                                # Extra, explicitly counted default-present comparison.
                                base=core.vsa_encoder.project_token_to_cortex(initial).float()
                                old,traces=reach._window(core,receiver,b,(base,),g.HORIZON)
                                baseline=obs.phases[0].levels[0].arms[0];control_ticks+=g.HORIZON
                                equivalence=(old[0].identity==baseline.arm.identity and tuple(e.identity for e in traces[0])==tuple(v.telemetry.identity for v in baseline.physical))
                                assert equivalence,"constant fixed schedule must reproduce default physical dwell"
                assert anchor==capture_native_checkpoint(core)
                records.append(row)
                if raw:raw_rows.append(dict(boundary=t._json_data(b),plan=t._json_data(plan),locked_plan=t._json_data(locked),observation=t._json_data(obs),evaluation=t._json_data(ev)))
            result.append(dict(rotation=rotation,attempts=records,source_ticks=ch().tick-start,probe_ticks=work,control_ticks=control_ticks,
                ready=ready,launched=launched,observed=sum(v["status"]=="observed" for v in records),
                locked=t._json_data(lock),lock_tick=lock_tick,locked_preflights=dict(locked_stats),locked_observed=locked_observed,
                default_constant_schedule_exact=equivalence,rollback=True,phase_hypotheses=hypotheses,
                independent_panel_status="insufficient_independent_panels",qualified_skills=0,statistics=dict(stats)))
            if raw:raw_groups.append(dict(rotation=rotation,records=raw_rows))
    out=dict(origin="native",organism="actual tiny CPU Flat 2x32, real VSA projection",target=target,vocabulary=list(range(9)),
        pulse_schedules=g.PULSES,horizon=g.HORIZON,registered_target_source="HMT11 independent discovery receipt winner h at horizon 8",
        full_excludes_first_three_hmt11_ready_boundaries=full,controlled_role_prior=True,production_enabled=False,
        independent_model_generalization=False,campaigns=result)
    if raw:out["raw_records"]=raw_groups
    return out


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeGradedTests(unittest.TestCase):
    def test_native_pulse_seam_and_default_equivalence(self):
        c=native_campaign()["campaigns"][0]
        self.assertTrue(c["rollback"])
        self.assertEqual(c["observed"],1)
        self.assertTrue(c["default_constant_schedule_exact"])
        self.assertEqual(c["probe_ticks"],g.WORK)
        self.assertEqual(c["control_ticks"],g.HORIZON)
        self.assertEqual(c["qualified_skills"],0)


if __name__=="__main__":unittest.main()
