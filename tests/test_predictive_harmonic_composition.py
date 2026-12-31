"""HMT-6 synthetic factorial contracts and real CPU native raw sequence."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ziwago.core import predictive_harmonic_composition as c
from ziwago.core import contextual_harmonic_atlas as x
from ziwago.core import native_causal_resonance as h
from test_contextual_harmonic_atlas import Fixture
from test_adaptive_harmonic_morphogenesis import chemistry


class CompositionFixture:
    def __init__(self,seed=42,planes=(1,2)):
        self.f=Fixture(seed);self.r=self.f.r;self.planes=planes
        atlas=x.initial_atlas(self.r,tick=0,origin="synthetic")
        for i,p in enumerate(planes):
            atlas,rep=x.consolidate_atlas(self.r,atlas,*self.f.panel(start=2+i*16,action_index=p))
            assert rep.status=="born",rep
        self.atlas=atlas
        self.graph=c.initial_graph(self.r,atlas)

    def queries(self,tick,*,planes=None,context=0):
        rows=[self.f.case(tick,context,action_index=i) for i in (planes or self.planes)]
        return tuple(c.Query(z.context,z.learning.sweep.action) for z in rows)

    def plan(self,tick,*,planes=(1,2),continuation=None,context=0,policy=c.CompositionPolicy()):
        u=self.queries(tick,planes=planes,context=context)
        v=np.arange(64,dtype=float)/64 if continuation is None else continuation
        e=c.propose(self.r,self.atlas,u,v,vocabulary=(10,11,12),origin="synthetic",policy=policy)
        assert len(e.plans)==1,e
        return e.plans[0]

    def case(self,tick,*,planes=(1,2),kind="good",continuation=None,ab=.08,ba=.035):
        p=self.plan(tick,planes=planes,continuation=continuation)
        return c.Case(p,observation_fixture(p,kind=kind,ab=ab,ba=ba),(10,10,10))

    def panel(self,*,start=50,planes=(1,2),kind="good",bad_panel="held",ab=.08):
        def row(i):
            return self.case(start+4*i,planes=planes,
                 kind=kind if ((bad_panel=="held" and i==2) or
                     (bad_panel=="protected" and i==4) or (bad_panel=="fresh" and i==6) or
                     (bad_panel=="fit" and i==0)) else "good",ab=ab)
        return (tuple(row(i) for i in range(2)),tuple(row(i) for i in range(2,4)),
                tuple(row(i) for i in range(4,6)),row(6),start+28)


def observation_fixture(plan,*,kind="good",ab=.08,ba=.035):
    ctx=plan.context;tick=ctx.tick;anchor=ctx.anchor_sha
    z=plan.actions[0].zone;other=(z+1)%len(ctx.previous_frame.zone_spikes)
    # Fully deterministic synthetic score law, explicitly NOT Flat.
    last=[0.,0.,.015,.012,.014,.010,ab,ba]
    if kind=="additive":
        last[6]=last[2]+last[3];last[7]=last[4]+last[5]
    elif kind=="reverse":
        last[6]=.035;last[7]=.09
    elif kind=="prediction_miss": last[6]+=.02
    elif kind=="position_confound":
        last=[0.,0.,.04,.04,.005,.005,.08,.01]
    if kind=="weak": last=[0.,0.,.001,.001,.001,.001,.0035,.002]
    traces=[]
    for j,s in enumerate(c.SCHEDULES):
        ws=[];chs=[]
        for k,d in enumerate(s):
            prefix=s[:k+1]
            start=anchor if k==0 else ws[-1].end_sha
            end=h._digest(anchor,prefix)
            cue=ctx.cue if k<2 else plan.continuation
            if d: cue=cue+plan.actions[d-1].native_delta
            scores=np.array([.1,.2,-.4])
            if k==2: scores[0]+=last[j]
            if kind=="retention_harm" and k==0 and d==1: scores[0]-=.03
            if kind=="prefix_mismatch" and j==6 and k==0: scores[0]+=.001
            if kind=="wrong_cue" and j==6 and k==2: cue=cue+.001
            if kind=="broken_chain" and j==6 and k==1: start="wrong"
            counts=np.zeros(len(ctx.previous_frame.zone_spikes),dtype=int)
            counts[z]=2;counts[other]=2
            tags=np.array([z,other,-1,-2]);active=tuple(sorted((z,other)))
            if kind=="boundary" and j==6 and k==2: tags[0]=-1
            if kind=="eventless" and k==2: tags[:]=-2;counts[:]=0
            if kind=="no_local": tags[0]=-1;counts[z]=0
            ch=replace(ctx.chemistry,tick=tick+k,time_ms=float(tick+k))
            if kind=="chem_closed" and j==6 and k==1: ch=replace(ch,atp=(.001,)*8)
            f=h.EventFrame(tick+k+1,active,counts,tags,(tags!=-1).astype(float),
                           "awake","chem",h._digest(anchor,prefix,"frame"))
            ws.append(h.Arm(start,end,anchor,cue,(10,11,12),scores,(f,)));chs.append(ch)
        traces.append(c.Trace(tuple(ws),tuple(chs)))
    if kind=="sham":
        tr=traces[1];ws=list(tr.windows);ws[-1]=replace(ws[-1],end_sha="different")
        traces[1]=replace(tr,windows=tuple(ws))
    return c.Observation("synthetic",ctx.receiver_id,anchor,tick,plan.identity,tuple(traces))


class CompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=CompositionFixture(42);cls.r=cls.f.r;cls.atlas=cls.f.atlas

    def assess(self,kind="good",**kwargs):
        case=self.f.case(50,kind=kind,**kwargs)
        return c.assess(self.r,self.atlas,case.plan,case.observation,targets=case.targets)

    def qualify(self,**kwargs):
        fit,held,protected,fresh,tick=self.f.panel(**kwargs)
        return c.qualify(self.r,self.atlas,self.f.graph,fit,held,protected,fresh,commit_chemistry=chemistry(tick,float(tick)))

    def test_factorial_adjusted_order_and_untreated_continuation(self):
        e=self.assess()
        self.assertEqual((e.status,e.direction),("ordered_synergy","AB"))
        np.testing.assert_allclose(e.metrics,(.045,.053,.042),rtol=0.,atol=1e-14)
        rev=self.assess("reverse")
        self.assertEqual((rev.status,rev.direction),("ordered_synergy","BA"))
        for k in ("additive","position_confound"):
            self.assertEqual(self.assess(k).status,"no_compositional_advantage")

    def test_false_qualification_controls(self):
        for kind,status in (
            ("chem_closed","chemistry_closed"),("eventless","eventless_window"),
            ("boundary","event_boundary"),("broken_chain","unmatched_chain"),
            ("wrong_cue","unexpected_impulse"),("prefix_mismatch","prefix_mismatch"),
            ("sham","sham_mismatch"),("no_local","missing_local_delivery"),
            ("retention_harm","retention_harm")):
            with self.subTest(kind=kind):
                self.assertEqual(self.assess(kind).status,status)

    def test_graph_qualification_prediction_and_snapshot(self):
        graph,r=self.qualify()
        self.assertEqual(r.status,"qualified")
        q=self.f.queries(82)
        v=np.arange(64,dtype=float)/64
        pred,rejected=c.predict(self.r,self.atlas,graph,q,v,vocabulary=(10,11,12))
        self.assertEqual(len(pred),1);self.assertEqual(pred[0].direction,"AB")
        self.assertFalse(rejected)
        self.assertAlmostEqual(pred[0].predicted_gain,.045)
        self.assertAlmostEqual(pred[0].empirical_lower,.043)
        self.assertEqual(pred[0].distance,0.)
        loaded=c.restore_graph(self.r,self.atlas,json.loads(json.dumps(c.export_graph(self.r,self.atlas,graph))),
                               origin="synthetic")
        self.assertEqual(loaded.identity,graph.identity)
        self.assertEqual(c.predict(self.r,self.atlas,loaded,q,v,vocabulary=(10,11,12))[0][0].edge_id,pred[0].edge_id)
        payload=c.export_graph(self.r,self.atlas,graph);payload["edges"][0]["radius"]*=2
        with self.assertRaises(ValueError): c.restore_graph(self.r,self.atlas,payload,origin="synthetic")
        with self.assertRaises(ValueError): c.restore_graph(self.r,self.atlas,c.export_graph(self.r,self.atlas,graph))

    def test_out_of_context_and_protection_and_holdout(self):
        for kind,panel,status in (
            ("prediction_miss","held","prediction_miss"),
            ("reverse","held","order_conflict"),
            ("retention_harm","protected","protected_retention_or_coverage"),
            ("additive","fresh","nonpositive_learning_panel")):
            with self.subTest(kind=kind):
                denied,r=self.qualify(kind=kind,bad_panel=panel)
                self.assertEqual(r.status,status);self.assertIs(denied,self.f.graph)
        graph,_=self.qualify()
        q=self.f.queries(82);v=np.arange(64,dtype=float)/64
        self.assertEqual(c.predict(self.r,self.atlas,graph,q,2*v,vocabulary=(10,11,12))[1][0][1],"outside_prediction_context")
        self.assertEqual(c.predict(self.r,self.atlas,graph,q,v,vocabulary=(10,12,11))[1][0][1],"vocabulary_changed")
        self.assertEqual(c.predict(self.r,self.atlas,graph,q,v,vocabulary=(10,11,12),dwell=2)[1][0][1],"horizon_changed")
        scaled=c.t.scaled_action(self.r,q[1].action,.97)
        changed=(q[0],c.Query(replace(q[1].context,action_id=scaled.identity),scaled))
        self.assertEqual(len(c.propose(self.r,self.atlas,changed,v,vocabulary=(10,11,12),
                                      origin="synthetic").plans),1)
        self.assertEqual(c.predict(self.r,self.atlas,graph,changed,v,vocabulary=(10,11,12))[1][0][1],
                         "outside_prediction_context")
        self.assertEqual(c.predict(self.r,self.atlas,graph,self.f.queries(74),v,vocabulary=(10,11,12))[1][0][1],
                         "stale_or_expired_prediction")
        self.assertEqual(c.predict(self.r,self.atlas,self.f.graph,q,v,vocabulary=(10,11,12))[1][0][1],"unqualified_pair")
        self.assertEqual(
                         c.propose(self.r,self.atlas,q,v,vocabulary=(10,11,12)).plans,())
        with self.assertRaises(ValueError): c.predict(self.r,replace(self.atlas,revision=99),graph,q,v,vocabulary=(10,11,12))

    def test_exact_common_boundary_no_duplicate_or_unbounded(self):
        q=self.f.queries(50);v=np.ones(64)
        with self.assertRaisesRegex(ValueError,"same|common"):
            c.propose(self.r,self.atlas,(q[0],self.f.queries(54)[1]),v,vocabulary=(10,11,12),origin="synthetic")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            c.propose(self.r,self.atlas,(q[0],q[0]),v,vocabulary=(10,11,12),origin="synthetic")
        result=c.propose(self.r,self.atlas,q,v,vocabulary=(10,11,12),origin="synthetic",
                         policy=c.CompositionPolicy(max_total_relative_norm=1e-10))
        self.assertEqual(result.refusals[0][1],"joint_norm_budget")
        p=self.f.plan(50)
        with self.assertRaises(ValueError): c.validate_plan(self.r,self.atlas,replace(p,gains=(.25,.25)),c.CompositionPolicy())

    def test_chronology_no_reuse_or_overlaps(self):
        fit,held,protected,fresh,tick=self.f.panel()
        bad=(fit[0],fit[0])
        denied,r=c.qualify(self.r,self.atlas,self.f.graph,bad,held,protected,fresh,commit_chemistry=chemistry(tick,float(tick)))
        self.assertIs(denied,self.f.graph);self.assertEqual(r.status,"nonindependent_or_stale")
        bad=(fit[0],self.f.case(52))
        denied,r=c.qualify(self.r,self.atlas,self.f.graph,bad,held,protected,fresh,commit_chemistry=chemistry(tick,float(tick)))
        self.assertEqual(r.status,"overlapping_trajectories")
        denied,r=c.qualify(self.r,self.atlas,self.f.graph,fit,held,protected,fresh,
                           commit_chemistry=replace(chemistry(tick,float(tick)),f_mod=0.))
        self.assertIs(denied,self.f.graph);self.assertEqual(r.status,"consolidation_chemistry_closed")

    def test_autonomous_ranking_of_two_qualified_edges(self):
        f=CompositionFixture(42,planes=(0,1,2));r=f.r;atlas=f.atlas;graph=f.graph
        for start,planes,ab in [(50,(0,1),.065),(82,(1,2),.09)]:
            fit,held,protected,fresh,tick=f.panel(start=start,planes=planes,ab=ab)
            graph,receipt=c.qualify(r,atlas,graph,fit,held,protected,fresh,commit_chemistry=chemistry(tick,float(tick)))
            self.assertEqual(receipt.status,"qualified")
        q=f.queries(114);v=np.arange(64,dtype=float)/64
        preds,refused=c.predict(r,atlas,graph,q,v,vocabulary=(10,11,12))
        self.assertEqual(len(preds),2);self.assertGreater(preds[0].empirical_lower,preds[1].empirical_lower)
        self.assertEqual(tuple(p.action.plane for p in preds[0].plan.queries),(1,2))
        self.assertEqual(refused[0][1],"unqualified_pair")
        qrev=tuple(reversed(q))
        self.assertEqual([x.edge_id for x in c.predict(r,atlas,graph,qrev,v,vocabulary=(10,11,12))[0]],[x.edge_id for x in preds])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeCompositionTests(unittest.TestCase):
    def test_actual_eight_arm_three_window_raw_contract(self):
        import torch
        from test_v19_spiking_language import tiny_core
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        from ziwago.core import adaptive_harmonic_morphogenesis as a
        from ziwago.organism import harmonic_native_probe as n
        from ziwago.organism import harmonic_composition_probe as nc
        from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/"vocab.json").write_text(json.dumps({"a":0,"b":1,"c":2,"ab":3}))
            (p/"merges.txt").write_text("#version: 0.2\na b\n")
            core=tiny_core()
            core.vsa_encoder=CompositionalVSABPEEncoder(str(p/"vocab.json"),str(p/"merges.txt"),n_base=3)
            core._vec64_cache={};core.spiking_language_loop.ensure_tokens([0,1,2])
            core.life.cfg.ticks_per_token=1
            r=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id="small-flat",module_to_zone=(0,1)*4)
            cue=core.vsa_encoder.project_token_to_cortex(1).float()
            last=core.vsa_encoder.project_token_to_cortex(2).float()
            tick=core.chemistry.tick
            qs=[]
            for plane in (0,1):
                pair=np.array([.2,-.4]);pair*=min(1.,.04*float(cue.norm())/np.linalg.norm(r.maps[0,plane]@pair))
                qs.append(h.PlaneAction(r.identity,r.owner,"controlled-sequence",tick,0,plane,0,pair,r.maps[0,plane]@pair,1.))
            anchor=capture_native_checkpoint(core)
            with self.assertRaisesRegex(ValueError,"work budget"):
                nc.run_fixed_sequence(core,r,qs,(.125,.125),cue,last,disposable=True,max_work_ticks=23)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            traces=nc.run_fixed_sequence(core,r,qs,(.125,.125),cue,last,disposable=True,
                                         max_work_ticks=24,max_ticks_per_arm=1)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            self.assertEqual(len(traces),8);self.assertEqual(traces[0].identity,traces[1].identity)
            for trace,sched in zip(traces,c.SCHEDULES):
                self.assertEqual(len(trace.windows),3)
                for k,w in enumerate(trace.windows):
                    self.assertEqual(w.frames[0].tick,tick+k+1)
                    self.assertEqual(trace.chemistry[k].tick,tick+k)
                    self.assertEqual(w.restored_sha,anchor.state["runtime_sha256"])
                    if k:self.assertEqual(w.start_sha,trace.windows[k-1].end_sha)
                    else:self.assertEqual(w.start_sha,traces[0].windows[0].start_sha)
                    base=n._numpy(cue if k<2 else last)
                    if sched[k]:
                        delta=qs[sched[k]-1].native_delta*.125
                        self.assertLessEqual(np.linalg.norm(w.cue-base-delta),1e-4*np.linalg.norm(delta))
                    else:np.testing.assert_array_equal(w.cue,base)
            # Real HMT2 transport discovery on the actual owner clock; an
            # empty native atlas must produce no fabricated composition.
            from test_adaptive_harmonic_morphogenesis import role_law
            table=core.vsa_encoder.compile_harmonic_microzones([0,1])
            law=replace(role_law(np.random.default_rng(42),np.full(8,3)),owner_id=r.owner)
            def ch(): return a.capture_native_chemistry(core.chemistry,r.zones,owner_id=r.owner)
            def advance():
                return core.life.present(core,cue,plastic_override=False,
                    hippocampal_learning_override=False,dwell_refractory_continuation=False,
                    capture_refractory_dwell=False,stop_on_zonal_event=False).zone_event_frames[-1]
            c0=ch();init=a.initial_resonance(r.geometry,c0)
            advance();c1=ch()
            before,_=a.advance_resonance(init,a.ResonanceEvent("native-sdr0",c1.tick,c1.time_ms,
                                       np.full(8,a.ACTIVE),table.bins[0],r.owner),c0)
            raw=advance();c2=ch()
            after,receipt=a.advance_resonance(before,a.ResonanceEvent("native-sdr1",c2.tick,c2.time_ms,
                                       np.full(8,a.ACTIVE),table.bins[1],r.owner),c1,law=law,modules=(0,))
            atlas=x.initial_atlas(r,tick=c2.tick,origin="native")
            graph=c.initial_graph(r,atlas)
            anchor2=capture_native_checkpoint(core)
            enum,preds,refused,observed=nc.probe_best_native(core,r,atlas,graph,before,after,
                receipt,raw,cue,last,disposable=True)
            self.assertEqual(anchor2,capture_native_checkpoint(core))
            self.assertTrue(enum.refusals)
            self.assertTrue(all(v=="empty_atlas_plane" for _,v in enum.refusals))
            self.assertEqual(enum.plans,());self.assertEqual(preds,());self.assertIsNone(observed)
            # No positive native edge is fabricated from this controlled scan.


if __name__=="__main__":
    unittest.main()
