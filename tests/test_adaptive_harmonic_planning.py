"""HMT-7 actual HMT2 evolution, synthetic policy outcomes, native raw closure."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from ziwago.core import adaptive_harmonic_planning as g
from test_contextual_harmonic_atlas import Fixture
from test_adaptive_harmonic_morphogenesis import chemistry,role_law
from test_threshold_harmonic_plasticity import make_sweep

a,h,x,c,t=g.a,g.h,g.x,g.c,g.t
VOCAB=(10,11,12)
CUE=np.ones(64)/8
LAST=np.arange(64,dtype=float)/64


class PlanningFixture:
    def __init__(self,seed=42,multiple=False):
        self.f=Fixture(seed);self.r=self.f.r
        atlas=x.initial_atlas(self.r,tick=0,origin="synthetic")
        for i,p in enumerate((1,2)):
            atlas,rep=x.consolidate_atlas(self.r,atlas,*self.f.panel(start=2+i*16,action_index=p))
            assert rep.status=="born",rep
        # Independently train a fresh-state plane on actual HMT2 third-event
        # transitions. All other planes retain their original initial contexts.
        for j,plane in enumerate((0,3) if multiple else (0,)):
            start=34+16*j
            rows=[self.fresh_case(start+2*i,kind="protected" if i in (4,5) else "onset",
                        plane=plane,effect=.05 if plane==0 else .04) for i in range(7)]
            atlas,rep=x.consolidate_atlas(self.r,atlas,rows[:2],rows[2:4],rows[4:6],rows[6],
                                       chemistry(start+15,float(start+15)))
            assert rep.status=="born",rep
        self.atlas=atlas;self.graph=g.initial_graph(self.r,atlas)

    def state(self,tick):
        r=self.r;f=self.f;c0=chemistry(tick-2,float(tick-2))
        init=a.initial_resonance(r.geometry,c0)
        before,_=a.advance_resonance(init,a.ResonanceEvent(f"prior-{tick}",tick-1,float(tick-1),
          np.full(8,a.ACTIVE),f.b1,r.owner),c0)
        after,receipt=a.advance_resonance(before,a.ResonanceEvent(f"case-{tick}",tick,float(tick),
          np.full(8,a.ACTIVE),f.b2,r.owner),chemistry(tick-1,float(tick-1)),law=f.law,modules=(2,))
        return before,after,receipt

    def frame(self,tick,delivered=True):
        tags=np.arange(8,dtype=int);counts=np.ones(8,dtype=int)
        if not delivered:tags[2]=-1;counts[2]=0
        return h.EventFrame(tick,tuple(range(8)),counts,tags,(tags!=-1).astype(float),
                         "awake","actual-synthetic-chem",f"frame-{tick}-{delivered}")

    def fresh_case(self,tick,kind="onset",plane=0,effect=.05):
        r=self.r;_,state,_=self.state(tick)
        post=chemistry(tick+1,float(tick+1));frame=self.frame(tick+1);anchor=f"fit-fresh-{tick}"
        after,receipt=g.evolve(r,state,chemistry(tick,float(tick)),post,frame,anchor,10,
                               self.f.b2,self.f.law,(2,))
        action=h.transport_actions(r,state,after,receipt,max_native_norm=1.)[plane]
        sweep=make_sweep(r,action,kind=kind,chem=post,anchor_override=anchor,effect=effect)
        ctx=x.capture_context(r,state,after,receipt,action,post,frame,CUE,anchor_sha=anchor,origin="synthetic")
        return x.ContextCase(ctx,t.LearningCase(sweep,10))

    def start(self,tick,*,continuation=LAST):
        r=self.r
        rows=[self.f.case(tick,action_index=i) for i in (1,2)]
        queries=tuple(c.Query(z.context,z.learning.sweep.action) for z in rows)
        e=c.propose(r,self.atlas,queries,continuation,vocabulary=VOCAB,origin="synthetic")
        assert len(e.plans)==1,e
        before,state,receipt=self.state(tick)
        return g.Start(e.plans[0],0,before,state,receipt,self.f.law,(2,),10,self.f.b2)

    def observe(self,start,graph=None,*,explore=True,kind="positive",effect=.09,exploration_rank=0):
        graph=graph or self.graph;r=self.r;tick=start.initial.tick;anchor=start.initial.anchor_sha
        traces=[]
        for j in range(6):
            applied=j in (2,3,4)
            # Controlled local delivery law: the initial dose opens the
            # observed zone; no-first histories have no local source for it.
            firstcue=CUE+(start.first_action.native_delta if applied else 0.)
            first_end=h._digest(anchor,int(applied))
            scores=np.array([.1,.2,-.4]);scores[0]+=(-.03 if kind=="retention_harm" else .01) if applied else 0.
            frame=self.frame(tick+1,applied or kind=="no_feedback")
            first=h.Arm("inner-"+anchor,first_end,anchor,firstcue,VOCAB,scores,(frame,))
            post=chemistry(tick+1,float(tick+1))
            if kind=="closed_chemistry" and applied:post=replace(post,atp=(.001,)*8)
            fresh=g.discover_after(r,self.atlas,start,first,post,applied=applied,policy=graph.policy)
            rd=g.select(r,self.atlas,graph,start,fresh,explore=explore,exploration_rank=exploration_rank) if j in (4,5) else None
            dose=g.frozen_dose(r,self.atlas,start,post) if j==3 else (
                  rd.candidate.action if rd is not None and rd.candidate is not None else None)
            status=("frozen" if dose is not None else "frozen_closed") if j==3 else (
                    rd.status if rd is not None else "no_second_dose")
            secondcue=CUE+(dose.native_delta if dose is not None else 0.)
            # All identical actual histories produce identical receipts and
            # scores, including when a policy abstains.
            second_end=h._digest(first_end,secondcue)
            final_effect=(effect if j==4 and dose is not None else
                          .045 if j==3 and dose is not None else .025 if applied else 0.)
            if kind=="no_advantage" and j==4 and dose is not None:final_effect=.03
            second=h.Arm(first_end,second_end,anchor,secondcue,VOCAB,np.array([.1,.2,-.4]),
                         (self.frame(tick+2,applied or dose is not None),))
            thirdcue=start.plan.continuation
            frame3=self.frame(tick+3,applied or dose is not None)
            if kind=="nonlocal" and j==4:
                tags=frame3.final_source.copy();tags[0]=-1
                counts=frame3.zone_spikes.copy();counts[0]=0
                frame3=replace(frame3,final_source=tags,zone_spikes=counts,activity=(tags!=-1).astype(float))
            if kind=="wrong_cue" and j==4:thirdcue=thirdcue+.001
            third=h.Arm(second_end,h._digest(second_end,thirdcue),anchor,thirdcue,VOCAB,
                       np.array([.1+final_effect,.2,-.4]),(frame3,))
            traces.append(g.Trace((first,second,third),(start.initial.chemistry,post,chemistry(tick+2,float(tick+2))),
                     fresh.identity,None if rd is None else rd.identity,None if dose is None else dose.identity,status))
        if kind=="forged_selection":traces[4]=replace(traces[4],decision_sha="forged")
        if kind=="forged_fresh":
            for j in (2,3,4):traces[j]=replace(traces[j],fresh_sha="forged")
        if kind=="sham":traces[1]=replace(traces[1],status="wrong")
        if kind=="prefix":
            w=traces[4].windows[0]
            traces[4]=replace(traces[4],windows=(replace(w,scores=w.scores+.001),*traces[4].windows[1:]))
        if kind=="broken_chain":
            w=traces[4].windows[2]
            traces[4]=replace(traces[4],windows=(*traces[4].windows[:2],replace(w,start_sha="wrong")))
        if kind=="abstention_mismatch":
            w=traces[5].windows[2]
            traces[5]=replace(traces[5],windows=(*traces[5].windows[:2],replace(w,scores=w.scores+.001)))
        return g.Observation("synthetic",start.identity,graph.identity,explore,tuple(traces),exploration_rank)

    def case(self,tick,**kwargs):
        s=self.start(tick);return g.Case(s,self.observe(s,**kwargs),(10,10,10))

    def panel(self,start=54,*,bad="positive",panel="held",effect=.09,exploration_rank=0,graph=None):
        def row(i):
            kind=bad if i=={"fit":0,"held":2,"protected":4,"fresh":6}[panel] else "positive"
            return self.case(start+4*i,kind=kind,effect=effect,exploration_rank=exploration_rank,graph=graph)
        r=[row(i) for i in range(7)]
        return r[:2],r[2:4],r[4:6],r[6],chemistry(start+28,float(start+28))


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=PlanningFixture();cls.r=cls.f.r;cls.atlas=cls.f.atlas;cls.graph=cls.f.graph

    def assess(self,kind="positive",**kwargs):
        z=self.f.case(54,kind=kind,**kwargs)
        return g.assess(self.r,self.atlas,self.graph,z.start,z.observation,targets=z.targets)

    def test_fresh_evolution_and_local_delivery(self):
        z=self.f.case(54);s=z.start;tr=z.observation.traces
        fresh=g.discover_after(self.r,self.atlas,s,tr[4].windows[0],tr[4].chemistry[1],
                              applied=True,policy=self.graph.policy)
        other=g.discover_after(self.r,self.atlas,s,tr[5].windows[0],tr[5].chemistry[1],
                              applied=False,policy=self.graph.policy)
        self.assertEqual(fresh.state.tick,s.state.tick+1)
        self.assertEqual(fresh.receipt.status,(a.ACTIVE,)*8)
        self.assertEqual(other.receipt.status[2],a.SILENT)
        self.assertNotEqual(g._state_sha(fresh.state),g._state_sha(other.state))
        self.assertEqual(len(fresh.candidates),1);self.assertEqual(other.candidates,())
        q=fresh.candidates[0];self.assertEqual(q.action.plane,0)
        self.assertNotEqual(q.action.plane,s.frozen_action.plane)
        self.assertEqual(q.context.anchor_sha,tr[4].windows[0].end_sha)
        self.assertEqual(q.action.source_tick,s.state.tick+1)
        self.assertNotEqual(q.action.source_id,s.state.last_source_id)
        missing=replace(
            tr[5].windows[0].frames[0],active_zones=tuple(i for i in range(8) if i!=2))
        _,receipt=g.evolve(self.r,s.state,s.initial.chemistry,tr[5].chemistry[1],missing,
                           "missing-actual-frame",s.source_token,s.source_bins,s.role,s.modules)
        self.assertEqual(receipt.status[2],a.MISSING)

    def test_closed_loop_positive_and_controls(self):
        e=self.assess()
        self.assertEqual(e.status,"adaptive_trajectory_positive")
        np.testing.assert_allclose(e.metrics,(.045,.065,.09),atol=1e-14)
        self.assertEqual(e.candidate.action.plane,0)
        for k,expected in (("no_advantage","no_adaptive_advantage"),("no_feedback","no_feedback_dependence"),("retention_harm","retention_harm"),
            ("forged_selection","selection_mismatch"),("forged_fresh","fresh_transition_mismatch"),
            ("nonlocal","nonlocal_event_boundary"),("prefix","prefix_mismatch"),
            ("wrong_cue","unexpected_impulse"),("broken_chain","unmatched_chain"),
            ("sham","sham_mismatch"),("abstention_mismatch","prefix_mismatch"),
            ("closed_chemistry","frozen_unavailable")):
            with self.subTest(kind=k):self.assertEqual(self.assess(k).status,expected)

    def test_certification_target_free_prediction_and_fail_closed(self):
        fit,held,protected,fresh,ch=self.f.panel()
        graph,r=g.qualify(self.r,self.atlas,self.graph,fit,held,protected,fresh,commit_chemistry=ch)
        self.assertEqual(r.status,"qualified")
        s=self.f.start(86);obs=self.f.observe(s,graph,explore=False)
        self.assertEqual(obs.traces[4].status,"certified_candidate")
        e=g.assess(self.r,self.atlas,graph,s,obs,targets=(10,10,10))
        self.assertEqual(e.status,"adaptive_trajectory_positive")
        self.assertEqual(e.candidate.action.plane,0)
        unqualified=self.f.observe(s,self.graph,explore=False)
        self.assertEqual(unqualified.traces[4].status,"abstain_no_certified_route")
        self.assertEqual(g.assess(self.r,self.atlas,self.graph,s,unqualified,targets=(10,10,10)).status,
                         "adaptive_abstention")
        out=self.f.start(90,continuation=LAST*2)
        obs=self.f.observe(out,graph,explore=False)
        self.assertEqual(obs.traces[4].status,"abstain_no_certified_route")
        reversed_seed=replace(self.f.start(94),first=1)
        reverse_observation=self.f.observe(reversed_seed,graph,explore=False)
        self.assertEqual(reverse_observation.traces[4].status,"abstain_no_certified_route")

    def test_holdout_protection_chronology_and_snapshot(self):
        for kind,panel,expected in (("no_advantage","fresh","nonpositive_learning_panel"),
              ("retention_harm","protected","protected_retention_or_coverage")):
            args=self.f.panel(bad=kind,panel=panel)
            state,r=g.qualify(self.r,self.atlas,self.graph,*args[:4],commit_chemistry=args[4])
            self.assertIs(state,self.graph);self.assertEqual(r.status,expected)
        fit,held,protected,fresh,ch=self.f.panel()
        held[0]=self.f.case(62,effect=.11)
        state,r=g.qualify(self.r,self.atlas,self.graph,fit,held,protected,fresh,commit_chemistry=ch)
        self.assertEqual(r.status,"prediction_miss");self.assertIs(state,self.graph)
        fit,held,protected,fresh,ch=self.f.panel()
        state,r=g.qualify(self.r,self.atlas,self.graph,[fit[0],fit[0]],held,protected,fresh,commit_chemistry=ch)
        self.assertEqual(r.status,"nonindependent_or_overlapping");self.assertIs(state,self.graph)
        state,r=g.qualify(self.r,self.atlas,self.graph,fit,held,protected,fresh,commit_chemistry=replace(ch,f_mod=0.))
        self.assertEqual(r.status,"consolidation_clock_or_chemistry")
        graph,r=g.qualify(self.r,self.atlas,self.graph,fit,held,protected,fresh,commit_chemistry=ch)
        self.assertEqual(r.status,"qualified")
        payload=json.loads(json.dumps(g.export_graph(self.r,self.atlas,graph)))
        loaded=g.restore_graph(self.r,self.atlas,payload,origin="synthetic")
        self.assertEqual(graph.identity,loaded.identity)
        with self.assertRaises(ValueError):g.restore_graph(self.r,self.atlas,payload)
        payload["routes"][0]["radius"]*=2
        with self.assertRaises(ValueError):g.restore_graph(self.r,self.atlas,payload,origin="synthetic")

    def test_certified_ranking_overrides_local_strength(self):
        f=PlanningFixture(42,multiple=True);r=f.r;atlas=f.atlas;graph=f.graph
        for start,rank,effect in ((70,0,.09),(102,1,.12)):
            fit,held,protected,fresh,ch=f.panel(start=start,exploration_rank=rank,effect=effect,graph=graph)
            graph,receipt=g.qualify(r,atlas,graph,fit,held,protected,fresh,commit_chemistry=ch)
            self.assertEqual(receipt.status,"qualified")
        s=f.start(134);obs=f.observe(s,graph,explore=False,effect=.12)
        e=g.assess(r,atlas,graph,s,obs,targets=(10,10,10))
        self.assertEqual(e.status,"adaptive_trajectory_positive")
        self.assertEqual(e.candidate.action.plane,3)
        fresh=g.discover_after(r,atlas,s,obs.traces[4].windows[0],obs.traces[4].chemistry[1],
                              applied=True,policy=graph.policy)
        self.assertEqual(len(fresh.candidates),2)
        local=g.select(r,atlas,graph,s,fresh,explore=True)
        self.assertEqual(local.candidate.action.plane,0)
        self.assertGreater(local.candidate.strength,e.candidate.strength)
        self.assertEqual(g.select(r,atlas,graph,s,fresh,explore=True,exploration_rank=2).status,
                         "abstain_exploration_rank_unavailable")
        with self.assertRaises(ValueError):g.select(r,atlas,graph,s,fresh,exploration_rank=1)
        refused=g.discover_after(r,atlas,s,obs.traces[4].windows[0],obs.traces[4].chemistry[1],
                              applied=True,policy=replace(graph.policy,max_inputs=1))
        self.assertEqual(refused.candidates,())
        self.assertIn(("candidates","candidate_budget"),refused.refusals)

    def test_no_fake_source_clock_and_role(self):
        s=self.f.start(54);z=self.f.case(54);tr=z.observation.traces[4]
        with self.assertRaises(ValueError):g.discover_after(self.r,self.atlas,s,tr.windows[0],
                    replace(tr.chemistry[1],tick=56),applied=True,policy=self.graph.policy)
        with self.assertRaises(ValueError):g.validate_start(self.r,self.atlas,replace(s,role=replace(s.role,latest_source_tick=55)),self.graph.policy)
        with self.assertRaises(ValueError):g.validate_start(self.r,self.atlas,replace(s,state=replace(s.state,time_ms=55.)),self.graph.policy)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativePlanningTests(unittest.TestCase):
    def test_actual_fresh_native_state_empty_atlas_rollback(self):
        import torch
        from test_v19_spiking_language import tiny_core
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        from ziwago.organism import harmonic_native_probe as n
        from ziwago.organism import harmonic_planning_probe as npb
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
            cue=core.vsa_encoder.project_token_to_cortex(1).float();last=core.vsa_encoder.project_token_to_cortex(2).float()
            table=core.vsa_encoder.compile_harmonic_microzones([0,1]);law=replace(
                       role_law(np.random.default_rng(42),np.full(8,3)),owner_id=r.owner)
            def ch():return a.capture_native_chemistry(core.chemistry,r.zones,owner_id=r.owner)
            c0=ch();init=a.initial_resonance(r.geometry,c0)
            core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,
                              dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
            c1=ch();state,_=a.advance_resonance(init,a.ResonanceEvent("controlled-prior",c1.tick,c1.time_ms,
                                       np.full(8,a.ACTIVE),table.bins[0],r.owner),c0)
            atlas=x.initial_atlas(r,tick=c1.tick,origin="native")
            pair=np.array([.2,-.4]);pair*=min(1.,.04*float(cue.norm())/np.linalg.norm(r.maps[0,0]@pair))
            action=h.PlaneAction(r.identity,r.owner,"controlled-first",c1.tick,0,0,r.zones[0],
                                 pair,r.maps[0,0]@pair,1.)
            anchor=capture_native_checkpoint(core)
            with self.assertRaisesRegex(ValueError,"work budget"):
                npb.probe_empty_atlas(core,r,atlas,state,law,(0,),1,last,action=action,disposable=True,max_work_ticks=2)
            fresh,windows,chem=npb.probe_empty_atlas(core,r,atlas,state,law,(0,),1,last,
                                                  action=action,disposable=True)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            self.assertEqual(fresh.state.tick,c1.tick+1)
            self.assertEqual(fresh.anchor,windows[0].end_sha)
            self.assertEqual(fresh.frame_sha,windows[0].frames[0].identity)
            self.assertEqual(fresh.candidates,())
            self.assertTrue(fresh.refusals)
            self.assertEqual(chem[1].tick,c1.tick+1)
            for k,w in enumerate(windows):
                self.assertEqual(w.frames[0].tick,c1.tick+k+1)
                self.assertEqual(w.restored_sha,anchor.state["runtime_sha256"])
                if k:self.assertEqual(w.start_sha,windows[k-1].end_sha)
            np.testing.assert_array_equal(windows[1].cue,n._numpy(cue))
            np.testing.assert_array_equal(windows[2].cue,n._numpy(last))
            expect=tuple(a.MISSING if windows[0].frames[0].status(z)=="unexposed" else
                a.ACTIVE if windows[0].frames[0].status(z)=="delivered" else a.SILENT for z in r.zones)
            self.assertEqual(fresh.receipt.status,expect)


if __name__=="__main__":
    unittest.main()
