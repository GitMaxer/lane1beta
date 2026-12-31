"""HMT8 measured multiscale controls and actual small-Flat rollback seam."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ziwago.core import multiscale_harmonic_foresight as f
from test_adaptive_harmonic_planning import PlanningFixture,CUE,LAST,VOCAB,chemistry
from test_adaptive_harmonic_morphogenesis import role_law

g,a,h,x=f.g,f.a,f.h,f.x


class ForesightFixture:
    def __init__(self,seed=42):
        self.p=PlanningFixture(seed,multiple=True)
        self.r,self.atlas,self.graph=self.p.r,self.p.atlas,self.p.graph
        self.book=f.initial_atlas(self.r,self.atlas)
        self.schedule=f.Schedule((12,11,12,10),(LAST,CUE,LAST,CUE))
    
    def case(self,tick,rank=0,effects=None,kind="positive"):
        s=self.p.start(tick);schedule=self.schedule
        # Explicit controlled score law. No native performance represented.
        effects=effects or ((.14,.11,.056,.055) if rank==0 else (.047,.10,.115,.13))
        obs=self.p.observe(s,exploration_rank=rank,effect=effects[0])
        tr=[]
        for j,row in enumerate(obs.traces):
            w=list(row.windows);ch=list(row.chemistry)
            for k in range(2,6):
                idx=k-2
                effect=(effects[idx] if j==4 and row.dose_id else
                        .045 if j==3 and row.dose_id else .025 if j in (2,3,4) else 0.)
                # identical actual prefix -> identical outcomes
                cue=schedule.cues[idx]
                if kind=="tail_impulse" and j==4 and k==5:cue=cue+.001
                scores=np.array([.1+effect,.2,-.4])
                if kind=="harm" and j==4 and k==4:scores[0]=-.1
                if kind=="sham" and j==1 and k==5:scores[0]+=.001
                frame=self.p.frame(tick+k+1,j in (2,3,4) or row.dose_id is not None)
                if kind=="nonlocal" and j==4 and k==5:
                    tags=frame.final_source.copy();tags[0]=-1
                    counts=frame.zone_spikes.copy();counts[0]=0
                    frame=replace(frame,final_source=tags,zone_spikes=counts,activity=(tags!=-1).astype(float))
                arm=h.Arm(w[k-1].end_sha,h._digest(w[k-1].end_sha,cue),s.initial.anchor_sha,
                          cue,VOCAB,scores,(frame,))
                if k==2:w[2]=arm
                else:w.append(arm);ch.append(chemistry(tick+k,float(tick+k)))
            if kind=="chain" and j==4:w[-1]=replace(w[-1],start_sha="bad-chain")
            tr.append(replace(row,windows=tuple(w),chemistry=tuple(ch)))
        final=tuple(chemistry(tick+6,float(tick+6)) for _ in tr)
        if kind=="terminal_clock":final=(*final[:4],replace(final[4],time_ms=float(tick+5)),final[5])
        return f.Case(s,schedule,f.Observation(schedule.identity,replace(obs,traces=tuple(tr)),final),(10,)*6)

    def assess(self,z,policy=f.Policy()):
        return f.assess(self.r,self.atlas,self.graph,z.start,z.schedule,z.observation,targets=z.targets,policy=policy)

    def panels(self,tick=76,rank=0,*,bad=None,index=6,effects=None):
        rows=[self.case(tick+i*8,rank,effects=effects,kind=bad if bad and i==index else "positive") for i in range(7)]
        return rows[:2],rows[2:4],rows[4:6],rows[6],chemistry(tick+56,float(tick+56))

    def qualify(self,book,*args):
        return f.qualify(self.r,self.atlas,self.graph,book,*args[:4],commit_chemistry=args[4])

    def choose(self,book,z):
        trace=z.observation.exploratory.traces[4]
        return f.choose(self.r,self.atlas,self.graph,book,z.start,z.schedule,trace.windows[0],trace.chemistry[1])


class ForesightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f=ForesightFixture()

    def test_exact_horizons_and_delayed_advantage(self):
        for rank,expected in ((0,(.095,.065,.01)),(1,(.002,.055,.085))):
            with self.subTest(rank=rank):
                e=self.f.assess(self.f.case(76,rank))
                self.assertEqual(e.status,"multiscale_positive")
                np.testing.assert_allclose(np.asarray(e.advantages)[:,0],expected,atol=1e-14)
                self.assertEqual(len(e.retention),6)
                self.assertEqual(np.asarray(e.margins).shape,(6,6))
        transient=self.f.assess(self.f.case(76,effects=(.16,.13,.06,.044)))
        self.assertEqual(transient.status,"terminal_advantage_missing")

    def test_native_chain_and_tail_integrity(self):
        for kind,expected in (("tail_impulse","intervention_in_untouched_tail"),("harm","multiscale_retention_harm"),
             ("sham","multiscale_prefix_mismatch"),("nonlocal","nonlocal_event_boundary"),
             ("chain","unmatched_multiscale_chain"),("terminal_clock","invalid_terminal_chemistry")):
            with self.subTest(kind=kind):
                self.assertEqual(self.f.assess(self.f.case(76,kind=kind)).status,expected)

    def test_independent_fit_certificates_and_target_free_ranking(self):
        b=self.f.book
        self.assertEqual(self.f.choose(b,self.f.case(76)).status,"abstain_no_certified_foresight")
        b,receipt=self.f.qualify(b,*self.f.panels())
        self.assertEqual(receipt.status,"qualified")
        d=self.f.choose(b,self.f.case(140))
        self.assertEqual(d.status,"certified_foresight");self.assertEqual(d.horizon,1)
        self.assertEqual(d.candidate.action.plane,0)
        b,receipt=self.f.qualify(b,*self.f.panels(140,1))
        self.assertEqual(receipt.status,"qualified")
        d=self.f.choose(b,self.f.case(204))
        self.assertEqual(d.status,"certified_foresight");self.assertEqual(d.horizon,2)
        self.assertEqual(d.candidate.action.plane,3)
        self.assertEqual(len(b.certificates),2)
        payload=json.loads(json.dumps(f.export_atlas(self.f.r,self.f.atlas,b)))
        loaded=f.restore_atlas(self.f.r,self.f.atlas,payload,origin="synthetic")
        self.assertEqual(loaded.identity,b.identity)
        self.assertEqual(self.f.choose(loaded,self.f.case(204)).candidate.action.plane,3)
        with self.assertRaises(ValueError):f.restore_atlas(self.f.r,self.f.atlas,payload)
        payload["certificates"][0]["lower"][0][0]+=.001
        with self.assertRaises(ValueError):f.restore_atlas(self.f.r,self.f.atlas,payload,origin="synthetic")
        z=self.f.case(204);z=replace(z,schedule=replace(z.schedule,tokens=(12,11,10,10)))
        self.assertEqual(self.f.choose(b,z).status,"abstain_no_certified_foresight")
        late=204+b.policy.planning.max_age_ticks
        self.assertEqual(self.f.choose(b,self.f.case(late)).status,"abstain_no_certified_foresight")

    def test_terminal_only_horizon_and_explicit_cost(self):
        panels=self.f.panels(rank=1,effects=(.047,.047,.03,.13))
        b,rep=self.f.qualify(self.f.book,*panels)
        self.assertEqual(rep.status,"qualified")
        z=self.f.case(140,1)
        self.assertEqual(self.f.choose(b,z).horizon,4)
        # Delay penalty can make an otherwise measured route uneconomic.
        costly=replace(b,policy=replace(b.policy,delay_penalty=.1))
        self.assertEqual(self.f.choose(costly,z).status,"abstain_no_certified_foresight")

    def test_negative_qualification_is_atomic(self):
        b=self.f.book
        for bad,index,expected in (("harm",4,"protected_retention_or_coverage"),("tail_impulse",6,"nonpositive_learning_panel")):
            with self.subTest(bad=bad):
                result,r=self.f.qualify(b,*self.f.panels(bad=bad,index=index))
                self.assertIs(result,b);self.assertEqual(r.status,expected)
        panels=self.f.panels()
        result,r=self.f.qualify(b,[panels[0][0]]*2,*panels[1:])
        self.assertIs(result,b);self.assertEqual(r.status,"nonindependent_or_overlapping")
        result,r=self.f.qualify(b,*panels[:4],replace(panels[4],f_mod=0.))
        self.assertIs(result,b);self.assertEqual(r.status,"consolidation_clock_or_chemistry")
        held=list(panels[1]);held[0]=self.f.case(92,effects=(.23,.20,.18,.17))
        result,r=self.f.qualify(b,panels[0],held,*panels[2:])
        self.assertIs(result,b);self.assertEqual(r.status,"prediction_miss")

    def test_hard_work_and_malformed_certificate(self):
        self.assertEqual(f.work_plan(f.Policy(),(0,1)),(0,1))
        for ranks in ((),(0,0),(0,1,2),(2,1)):
            with self.subTest(ranks=ranks),self.assertRaises(ValueError):f.work_plan(f.Policy(),ranks)
        with self.assertRaises(ValueError):f.work_plan(replace(f.Policy(),max_work_ticks=71),(0,1))
        b,rep=self.f.qualify(self.f.book,*self.f.panels())
        self.assertEqual(rep.status,"qualified")
        cert=replace(b.certificates[0],lower=((0.,0.,0.),)*3)
        with self.assertRaises(ValueError):f.validate_atlas(self.f.r,self.f.atlas,replace(b,certificates=(cert,)))


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeForesightTests(unittest.TestCase):
    def test_actual_six_ticks_and_sham_rollback(self):
        import torch
        from test_v19_spiking_language import tiny_core
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        from ziwago.organism import harmonic_native_probe as n
        from ziwago.organism import harmonic_foresight_probe as fp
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
            r=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id="small-flat-eight",module_to_zone=(0,1)*4)
            cue=core.vsa_encoder.project_token_to_cortex(1).float()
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
            schedule=fp.capture_schedule(core,(2,1,0,2));anchor=capture_native_checkpoint(core)
            with self.assertRaisesRegex(ValueError,"work budget"):
                fp.probe_empty_atlas(core,r,atlas,state,law,(0,),1,schedule,action=action,disposable=True,
                                     policy=replace(f.Policy(),max_work_ticks=17))
            self.assertEqual(anchor,capture_native_checkpoint(core))
            rows=fp.probe_empty_atlas(core,r,atlas,state,law,(0,),1,schedule,action=action,disposable=True)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            self.assertEqual(len(rows),3)
            for fresh,windows,chem,post in rows:
                self.assertEqual(len(windows),6)
                self.assertEqual(fresh.candidates,())
                self.assertEqual(fresh.anchor,windows[0].end_sha)
                self.assertEqual(fresh.state.tick,c1.tick+1)
                self.assertEqual(post.tick,c1.tick+6)
                for k,w in enumerate(windows):
                    self.assertEqual(w.frames[0].tick,c1.tick+k+1)
                    self.assertEqual(w.restored_sha,anchor.state["runtime_sha256"])
                    if k:self.assertEqual(w.start_sha,windows[k-1].end_sha)
                    if k>=2:np.testing.assert_array_equal(w.cue,schedule.cues[k-2])
            self.assertEqual([w.identity for w in rows[0][1]],[w.identity for w in rows[1][1]])
            np.testing.assert_array_equal(rows[2][1][1].cue,n._numpy(cue))


if __name__=="__main__":unittest.main()
