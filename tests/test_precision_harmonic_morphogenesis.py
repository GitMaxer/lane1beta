"""HMT10 numeric recovery, independently locked acquisition and real Flat bridge."""
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from collections import Counter

import numpy as np
from ziwago.core import precision_harmonic_morphogenesis as d
from test_native_harmonic_skill_binding import SkillFixture,Fixture,VOCAB
from test_native_causal_resonance import setup
from test_threshold_harmonic_plasticity import make_sweep
from test_adaptive_harmonic_morphogenesis import chemistry

a,h,t,s,x=d.a,d.h,d.t,d.s,d.x


def fixture(seed=42,scale=1.):
    z=SkillFixture.__new__(SkillFixture);z.f=Fixture(seed)
    r,w,*_=setup(seed)
    z.r=h.build_receiver(r.geometry,(w*scale).astype(np.float32),owner=r.owner,zones=r.zones)
    return z,s.initial_bank(z.r,tick=0,origin="synthetic")


def controlled_sweep(z,b,plane,threshold,*,kind="onset"):
    raw=make_sweep(z.r,plane.action,threshold=threshold.levels[1],effect=.25,kind=kind,
                   policy=threshold,chem=b.post,anchor_override=b.anchor)
    rows=[]
    for sample in raw.samples:
        arms=[]
        q=t.scaled_action(z.r,plane.action,sample.fraction)
        fp=b.initial.cue.astype(np.float32)
        for i,w in enumerate((sample.probe.base,sample.probe.sham,sample.probe.plus,sample.probe.minus)):
            scores=np.full(len(VOCAB),-3.);scores[:3]=w.scores
            cue=(fp+(0,0,1,-1)[i]*q.native_delta.astype(np.float32)).astype(np.float64)
            arms.append(replace(w,cue=cue,scores=scores,vocabulary=VOCAB))
        rows.append(replace(sample,probe=replace(sample.probe,base=arms[0],sham=arms[1],
                                                plus=arms[2],minus=arms[3])))
    return replace(raw,samples=tuple(rows))


def atomic(z,b,plane,threshold,*,kind="onset",target=10):
    state,receipt=s.boundary_state(z.r,b)
    ctx=x.capture_context(z.r,b.before,state,receipt,plane.action,b.post,b.frame,b.initial.cue,
                          anchor_sha=b.anchor,origin="synthetic")
    return s.AtomicCase(b,x.ContextCase(ctx,t.LearningCase(
            controlled_sweep(z,b,plane,threshold,kind=kind),target)))


class PrecisionTests(unittest.TestCase):
    def test_strict_lattice_recovery_and_no_amplification(self):
        z,bank=fixture(scale=.03);b=z.boundary(10)
        plan=d.propose(z.r,bank,b)
        self.assertEqual(len(plan.planes),32)
        self.assertEqual(sum(p.action is not None for p in plan.planes),4)
        self.assertFalse(any(p.mode=="stock" for p in plan.planes))
        q=plan.selected;self.assertEqual(q.mode,"lattice")
        self.assertEqual(plan.identity,d.propose(z.r,bank,b).identity)
        self.assertLessEqual(q.worst_error,1.)
        self.assertEqual(len(q.levels),3);self.assertEqual(q.physical_ticks,12)
        self.assertIn(q.levels,d.TRIPLES)
        state,receipt=s.boundary_state(z.r,b)
        original=h.transport_actions(z.r,b.before,state,receipt,max_native_norm=bank.policy.planning.max_native_norm)
        self.assertIn(q.action.identity,[u.identity for u in original])
        for f in q.levels:
            self.assertTrue(s.fp32_realizable(b.initial.cue,t.scaled_action(z.r,q.action,f).native_delta))
        self.assertEqual(replace(plan.threshold,levels=bank.atlas.threshold_policy.levels),
                         bank.atlas.threshold_policy)
        self.assertEqual(d.locked_plane(z.r,bank,b,q.address,plan.threshold).levels,q.levels)

    def test_precision_and_chemistry_abstention(self):
        z,bank=fixture(scale=.0001);b=z.boundary(10)
        self.assertIsNone(d.propose(z.r,bank,b).selected)
        self.assertIsNone(d.roundoff(np.ones(64),np.full(64,1e-10)))
        z,bank=fixture();b=z.boundary(10)
        b=replace(b,post=replace(b.post,ne=0.))
        plan=d.propose(z.r,bank,b)
        self.assertIsNone(plan.selected)
        self.assertTrue(all(p.status=="chemistry_closed" for p in plan.planes if p.action is not None))
        with self.assertRaisesRegex(ValueError,"exact canonical FP32"):
            d.roundoff(np.full(64,.1),np.full(64,.001))

    def test_all_plane_vs_original_frozen_address(self):
        z,bank=fixture();b=z.boundary(10)
        plan=d.propose(z.r,bank,b)
        self.assertEqual(plan.selected.mode,"stock")
        self.assertNotEqual(plan.selected.address,(0,0))
        self.assertEqual(plan.planes[0].status,"no_transport")
        self.assertEqual(plan.planes[0].physical_ticks,0)
        locked=d.locked_plane(z.r,bank,b,(0,0),plan.threshold)
        self.assertFalse(locked.levels)
        with self.assertRaisesRegex(ValueError,"only a predeclared"):
            d.locked_plane(z.r,bank,b,plan.selected.address,replace(plan.threshold,min_gain=.01))

    def test_hypothesis_separation_replay_and_refusals(self):
        z,bank=fixture();b=z.boundary(10,token=40)
        plan=d.propose(z.r,bank,b);th=plan.threshold
        raw=controlled_sweep(z,b,plan.selected,th)
        hyp,out=d.discover(z.r,bank,b,plan,raw)
        self.assertIsNotNone(hyp);self.assertEqual(hyp.target,10)
        self.assertTrue(any(v.threshold_status=="bracketed_threshold" for v in out))
        self.assertEqual(len(bank.skills),0)
        d.validate_hypothesis(z.r,bank,hyp)
        with self.assertRaises(ValueError):d.validate_hypothesis(z.r,bank,replace(hyp,target=11))
        with self.assertRaisesRegex(ValueError,"changed discovery plan"):
            d.inspect(z.r,bank,b,replace(plan,selected=plan.planes[0]),raw)
        with self.assertRaisesRegex(ValueError,"raw sweep not bound"):
            d.inspect(z.r,bank,b,plan,replace(raw,samples=raw.samples[1:]))
        control=controlled_sweep(z,b,plan.selected,th,kind="sham")
        self.assertIsNone(d.discover(z.r,bank,b,plan,control)[0])
        locked=s.initial_bank(z.r,tick=11,origin="synthetic",threshold_policy=th)
        rows=[]
        for i in range(7):
            nxt=z.boundary(14+i*3,token=41+i)
            pp=d.locked_plane(z.r,bank,nxt,plan.selected.address,th)
            self.assertEqual(pp.levels,th.levels)
            rows.append(atomic(z,nxt,pp,th,kind="protected" if i in (4,5) else "onset"))
        before=locked.identity
        bad,rep=d.acquire(z.r,bank,locked,hyp,0,"factor",[
            atomic(z,b,plan.selected,th),rows[1]],rows[2:4],rows[4:6],rows[6],
            commit_chemistry=chemistry(36,36.))
        self.assertIs(bad,locked);self.assertEqual(rep.status,"discovery_reuse_or_context_change")
        wrong=replace(rows[0],case=replace(rows[0].case,learning=replace(rows[0].learning,target=11)))
        bad,rep=d.acquire(z.r,bank,locked,hyp,0,"factor",[wrong,rows[1]],rows[2:4],rows[4:6],rows[6],
            commit_chemistry=chemistry(36,36.))
        self.assertIs(bad,locked);self.assertEqual(rep.status,"unmatched_discovery_objective")
        acquired,rep=d.acquire(z.r,bank,locked,hyp,0,"factor",rows[:2],rows[2:4],rows[4:6],rows[6],
            commit_chemistry=chemistry(36,36.))
        self.assertEqual(rep.status,"acquired",rep)
        self.assertEqual(len(acquired.skills),1);self.assertEqual(locked.identity,before)
        self.assertNotIn(b.form,acquired.skills[0].forms)


def native_campaign(*,full=False,raw=False):
    """Actual small CPU Flat, two separately initialized controlled role laws.

    Each source form and shift is registered before any causal rollout.
    Each boundary runs at most one ladder, all arms roll back exactly.
    """
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.organism import harmonic_native_probe as n
    from ziwago.organism import harmonic_skill_probe as skill
    from ziwago.organism import harmonic_precision_probe as probe
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

    torch.set_num_threads(1)
    results=[];raw_records=[]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"vocab.json").write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (root/"merges.txt").write_text("#version: 0.2\n")
        for rotation in ((3,97) if full else (97,)):
            torch.manual_seed(19)
            core=tiny_core()
            core.vsa_encoder=CompositionalVSABPEEncoder(str(root/"vocab.json"),str(root/"merges.txt"),n_base=9)
            core._vec64_cache={};core.spiking_language_loop.ensure_tokens(list(range(9)))
            core.eos_token_id=8;core.life.cfg.ticks_per_token=1
            r=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id=f"small-flat-role-{rotation}",
                                 module_to_zone=(0,1)*4)
            table=core.vsa_encoder.compile_harmonic_microzones(list(range(8)))
            def pair(label,bins):
                return a.h.PairBatch(tuple(f"{label}-{i}" for i in range(len(bins))),
                         bins,a.h.shift_bins(bins,np.full(8,rotation)),np.ones(bins.shape[:2],bool))
            law=a.qualify_role_transport(a.RolePairEvidence(r.owner,(0,)*4,pair("fit",table.bins[:4])),
                                         a.RolePairEvidence(r.owner,(0,)*4,pair("held",table.bins[4:])))
            def ch():return a.capture_native_chemistry(core.chemistry,r.zones,owner_id=r.owner)
            start=ch().tick;state=a.initial_resonance(r.geometry,ch());bank=s.initial_bank(r,tick=start)
            modules=tuple(range(h.M));records=[];hist=Counter();point_hist=Counter()
            physical=0;hyp=None;raw_group=[];threshold_hist=Counter();smooth_hist=Counter();winner_hist=Counter()
            def advance(source,initial):
                nonlocal state
                pre=ch();cue=core.vsa_encoder.project_token_to_cortex(source).float()
                out=core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,
                    dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
                b=skill.capture_boundary(core,r,state,pre,out.zone_event_frames[-1],source,initial,law,modules,
                                         disposable=True)
                state,_=s.boundary_state(r,b)
                return b
            # Warmup and prospectively fixed forms; no dependence on responses.
            for i in range(8 if full else 2):advance(i%8,(i+1)%8)
            forms=[(i%8,(i*3+1+i//8)%8) for i in range(24 if full else 3)]
            for i,(source,initial) in enumerate(forms):
                b=advance(source,initial);anchor=capture_native_checkpoint(core)
                status,plan,ctx,sweep=probe.explore(core,r,bank,b,disposable=True)
                assert anchor==capture_native_checkpoint(core)
                assert len(plan.planes)==32
                hist.update(v.status for v in plan.planes)
                point_hist.update(q.status for v in plan.planes for q in v.points)
                fixed=plan.planes[(i%2)*h.P]
                row=dict(tick=b.post.tick,form=[source,initial],role=rotation,prior_delivery=b.frame.final_source.tolist(),
                         observed_transport=sum(v.action is not None for v in plan.planes),
                         fixed_address=list(fixed.address),fixed_stock_ready=fixed.mode=="stock",
                         any_stock_ready=any(v.mode=="stock" for v in plan.planes),
                         all_plane_status=status,selected=None if plan.selected is None else list(plan.selected.address),
                         selected_mode=None if plan.selected is None else plan.selected.mode,
                         levels=[] if plan.selected is None else list(plan.selected.levels),
                         worst_roundoff=None if plan.selected is None else plan.selected.worst_error,
                         raw_arms=0 if sweep is None else 4*len(sweep.samples),outcomes=[],raw_winners=[])
                # numpy scalars are converted by ._json_data in the receipt.
                if sweep is not None:
                    candidate,observed=d.discover(r,bank,b,plan,sweep)
                    row["outcomes"]=t._json_data(observed)
                    threshold_hist.update(v.threshold_status for v in observed)
                    smooth_hist.update(q for v in observed for q in v.smooth_statuses)
                    row["raw_winners"]=[[arm.vocabulary[int(np.argmax(arm.scores))]
                           for arm in (z.probe.base,z.probe.sham,z.probe.plus,z.probe.minus)] for z in sweep.samples]
                    winner_hist.update("".join(chr(97+k) if k!=8 else "E" for k in pattern)
                                       for pattern in row["raw_winners"])
                    physical+=row["raw_arms"]
                    if hyp is None and candidate is not None:hyp=candidate
                records.append(row)
                if raw:
                    raw_group.append(dict(boundary=t._json_data(b),plan=t._json_data(plan),
                        context=t._json_data(ctx),sweep=None if sweep is None else t.export_sweep_receipt(r,sweep,policy=plan.threshold)))
            confirmation=[];qualified=0;acquisition_status="no_bracketed_exploratory_winner"
            if hyp is not None and full:
                locked=s.initial_bank(r,tick=ch().tick,threshold_policy=hyp.plan.threshold)
                panels=[]
                for i in range(7):
                    # Fixed disjoint sensory forms (initial offset 5 from source);
                    # refuse overlaps rather than replace them with favorable cases.
                    source=i;initial=(i+5)%8
                    advance((source+2)%8,source);b=advance(source,initial)
                    anchor=capture_native_checkpoint(core)
                    status,ctx,sweep=probe.repeat(core,r,bank,b,hyp,disposable=True)
                    assert anchor==capture_native_checkpoint(core)
                    target=4 if i in (4,5) else hyp.target
                    confirmation.append(dict(form=[source,initial],status=status,target=target,
                        arms=0 if sweep is None else 4*len(sweep.samples)))
                    if sweep is not None:
                        physical+=4*len(sweep.samples)
                        panels.append(s.AtomicCase(b,x.ContextCase(ctx,t.LearningCase(sweep,target))))
                    if raw:raw_group.append(dict(confirmation=i,boundary=t._json_data(b),
                        context=t._json_data(ctx),sweep=None if sweep is None else t.export_sweep_receipt(r,sweep,policy=hyp.plan.threshold)))
                advance(7,6);advance(6,7)
                acquisition_status="incomplete_locked_panels"
                if len(panels)==7:
                    anchor=capture_native_checkpoint(core)
                    locked,rep=d.acquire(r,bank,locked,hyp,0,"discovered-local-factor",panels[:2],
                        panels[2:4],panels[4:6],panels[6],commit_chemistry=ch())
                    assert anchor==capture_native_checkpoint(core)
                    qualified=len(locked.skills);acquisition_status=rep.status
            results.append(dict(rotation=rotation,controlled_role_prior=True,attempts=records,
                plane_statuses=dict(hist),precision_points=dict(point_hist),
                threshold_outcomes=dict(threshold_hist),smooth_outcomes=dict(smooth_hist),
                raw_winner_patterns=dict(winner_hist),winner_pattern_order=["base","sham","plus","minus"],
                source_ticks=ch().tick-start,
                physical_probe_ticks=physical,observed_sweeps=sum(v["all_plane_status"]=="observed" for v in records),
                fixed_stock_ready=sum(v["fixed_stock_ready"] for v in records),
                any_stock_ready=sum(v["any_stock_ready"] for v in records),
                lattice_sweeps=sum(v["all_plane_status"]=="observed" and v["selected_mode"]=="lattice" for v in records),
                hypothesis_target=None if hyp is None else hyp.target,confirmation=confirmation,
                acquisition_status=acquisition_status,qualified_skills=qualified,rollback=True))
            if raw:raw_records.append(dict(rotation=rotation,records=raw_group,
                        hypothesis=None if hyp is None else hyp.identity))
    result=dict(origin="native",organism="actual tiny CPU Flat 2x32, real VSA projection",
        vocabulary=list(range(9)),campaigns=results,production_enabled=False,
        true_linguistic_role_acquired=False,raw_sequence_claim=False)
    if raw:result["raw_records"]=raw_records
    return result


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativePrecisionTests(unittest.TestCase):
    def test_actual_native_precision_bridge(self):
        result=native_campaign()
        r=result["campaigns"][0]
        self.assertEqual(len(r["attempts"]),3)
        self.assertEqual(sum(r["plane_statuses"].values()),96)
        self.assertTrue(r["rollback"])
        self.assertLessEqual(r["physical_probe_ticks"],3*d.Policy().max_probe_ticks)


if __name__=="__main__":unittest.main()
