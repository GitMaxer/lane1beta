"""HMT9 independent acquisition, genuinely free synthetic law, native seams."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from ziwago.core import native_harmonic_skill_binding as s
from test_contextual_harmonic_atlas import Fixture
from test_adaptive_harmonic_morphogenesis import chemistry
from test_threshold_harmonic_plasticity import make_sweep

g,a,h,x,t=s.g,s.a,s.h,s.x,s.t
VOCAB=tuple(range(10,100))
EOS=12
CUE=np.ones(64)/8


class SkillFixture:
    """Controlled synthetic response law, not Flat learning or language."""
    def __init__(self,seed=42):
        self.f=Fixture(seed);self.r=self.f.r
        self.bank=s.initial_bank(self.r,tick=0,origin="synthetic")
        for i,(phase,group,plane) in enumerate(((0,0,1),(0,1,2),(1,0,0),(1,1,3))):
            start=4+i*24
            panels=self.panels(start,phase,group,plane,form_start=20+i*7)
            self.bank,rep=s.acquire(self.r,self.bank,phase,f"factor-{phase}-{group}",*panels[:4],
                                  commit_chemistry=panels[4])
            assert rep.status=="acquired",(phase,group,rep)

    def row(self,token,group=0):
        # Distinct token IDs may have the same synthetic semantic cue.
        # This controlled equivalence is expressly not a real BPE claim.
        return s.TokenCue(token,CUE*(1 if group==0 else -1),self.f.b2)

    def frame(self,tick,regime="initial"):
        tags=np.append(np.arange(8,dtype=int),-1);counts=np.ones(8,dtype=int)
        if regime=="fresh":tags[-1]=2;counts[2]=2
        if regime=="no_seed":tags[2]=-1;counts[2]=0
        return h.EventFrame(tick,tuple(range(8)),counts,tags,(tags!=-1).astype(float),
                         "awake","controlled-chem",f"frame-{tick}-{regime}")

    def before(self,tick):
        # Reproduce actual HMT2 algebra from two prior synthetic events;
        # never construct a chart from the desired candidate.
        r=self.r;f=self.f;c0=chemistry(tick-3,float(tick-3))
        init=a.initial_resonance(r.geometry,c0)
        state,_=a.advance_resonance(init,a.ResonanceEvent(f"prior-{tick}",tick-2,float(tick-2),
               np.full(8,a.ACTIVE),f.b1,r.owner),c0)
        state,_=a.advance_resonance(state,a.ResonanceEvent(f"case-{tick}",tick-1,float(tick-1),
               np.full(8,a.ACTIVE),f.b2,r.owner),chemistry(tick-2,float(tick-2)),law=f.law,modules=(2,))
        return state

    def boundary(self,tick,group=0,token=60,previous=13):
        return s.Boundary(self.before(tick),chemistry(tick-1,float(tick-1)),chemistry(tick,float(tick)),
                   self.frame(tick),f"anchor-{tick}",self.row(previous,group),self.row(token,group),
                   self.f.law,(2,),VOCAB,EOS)

    def fresh_boundary(self,tick,group=0,token=60,previous=13):
        b=self.boundary(tick-1,group,token=previous,previous=14)
        state,_=s.boundary_state(self.r,b)
        return s.Boundary(state,b.post,chemistry(tick,float(tick)),self.frame(tick,"fresh"),
                   f"anchor-{tick}",b.initial,self.row(token,group),b.role,b.modules,VOCAB,EOS)

    def atom(self,tick,phase,group,plane,token,kind="onset"):
        b=(self.boundary if phase==0 else self.fresh_boundary)(tick,group,token=token)
        state,receipt=s.boundary_state(self.r,b)
        q=next(v for v in h.transport_actions(self.r,b.before,state,receipt,max_native_norm=1.) if v.plane==plane)
        sweep=make_sweep(self.r,q,kind=kind,chem=b.post,anchor_override=b.anchor)
        # Expand the controlled three-score fixture to the explicit ordered
        # vocabulary without changing its margin; adapt the whole cue arm.
        samples=[]
        for sample in sweep.samples:
            arms=[]
            for j,w in enumerate((sample.probe.base,sample.probe.sham,sample.probe.plus,sample.probe.minus)):
                cue=b.initial.cue+(0,0,1,-1)[j]*sample.fraction*q.native_delta
                scores=np.full(len(VOCAB),-3.);scores[:3]=w.scores
                arms.append(replace(w,cue=cue,scores=scores,vocabulary=VOCAB))
            probe=replace(sample.probe,base=arms[0],sham=arms[1],plus=arms[2],minus=arms[3])
            samples.append(replace(sample,probe=probe))
        sweep=replace(sweep,samples=tuple(samples))
        ctx=x.capture_context(self.r,b.before,state,receipt,q,b.post,b.frame,b.initial.cue,
                              anchor_sha=b.anchor,origin="synthetic")
        return s.AtomicCase(b,x.ContextCase(ctx,t.LearningCase(sweep,10)))

    def panels(self,start,phase,group,plane,form_start=20):
        rows=[self.atom(start+i*3,phase,group,plane,form_start+i,
                         "protected" if i in (4,5) else "onset") for i in range(7)]
        return rows[:2],rows[2:4],rows[4:6],rows[6],chemistry(start+21,float(start+21))

    def observe(self,b,group,bank=None,*,protected=False,kind="positive"):
        bank=bank or self.bank
        traces=[];target=(10,11,EOS) if group==0 else (11,10,EOS)
        for arm in s.ARMS:
            steps=[];row=b.initial
            for k in range(bank.policy.max_steps):
                choice=s.choose(self.r,bank,b,arm,k,row,steps)
                action=choice.action
                cue=row.cue if action is None else row.cue+action.native_delta
                start=b.anchor if k==0 else steps[-1].window.end_sha
                end=h._digest(start,cue);tick=b.post.tick+k
                pre=b.post if k==0 else steps[-1].post;post=chemistry(tick+1,float(tick+1))
                if k==0:
                    winner=target[0] if protected or action is not None else EOS
                    regime="fresh" if action is not None else "no_seed"
                elif k==1:
                    winner=target[1] if protected or (action is not None and steps[0].entry_id is not None) else EOS
                    regime="fresh" if action is not None else "no_seed"
                else:
                    winner=EOS;regime="fresh"
                scores=np.full(len(VOCAB),-3.);scores[VOCAB.index(winner)]=.5
                w=h.Arm(start,end,b.anchor,cue,VOCAB,scores,(self.frame(tick+1,regime),))
                step=s.capture_step(row,choice,w,pre,post);steps.append(step)
                if step.winner==EOS:break
                row=self.row(step.winner,group)
            traces.append(s.Trace(tuple(steps),"eos" if steps[-1].winner==EOS else "cap"))
        if kind=="teacher":
            tr=traces[6];st=replace(tr.steps[1],source=self.row(77,group))
            traces[6]=replace(tr,steps=(tr.steps[0],st,*tr.steps[2:]))
        if kind=="winner":
            tr=traces[6];st=replace(tr.steps[0],winner=78)
            traces[6]=replace(tr,steps=(st,*tr.steps[1:]))
        if kind=="stop":
            traces[6]=replace(traces[6],stop="cap")
        if kind=="sham":
            tr=traces[1];st=tr.steps[0];w=replace(st.window,end_sha="bad-sham")
            traces[1]=replace(tr,steps=(replace(st,window=w),*tr.steps[1:]))
        if kind=="nonlocal":
            tr=traces[6];st=tr.steps[1];frame=st.window.frames[0];cnt=frame.zone_spikes.copy();cnt[0]+=1
            w=replace(st.window,frames=(replace(frame,zone_spikes=cnt),))
            traces[6]=replace(tr,steps=(tr.steps[0],replace(st,window=w),*tr.steps[2:]))
        if kind=="wrong_choice":
            tr=traces[6];st=replace(tr.steps[1],choice_sha="forged")
            traces[6]=replace(tr,steps=(tr.steps[0],st,*tr.steps[2:]))
        return s.Observation("synthetic",bank.identity,b.identity,tuple(traces)),target

    def sequence_case(self,tick,group,token,*,protected=False,kind="positive"):
        b=self.boundary(tick,group,token=token)
        obs,target=self.observe(b,group,protected=protected,kind=kind)
        return s.SequenceCase(b,obs,(f"factor-0-{group}",f"factor-1-{group}"),target)


class SkillBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.f=SkillFixture()

    def test_independent_atoms_and_snapshot(self):
        z=self.f;self.assertEqual(len(z.bank.skills),4)
        blob=json.loads(json.dumps(s.export_bank(z.r,z.bank)))
        restored=s.restore_bank(z.r,blob,origin="synthetic")
        self.assertEqual(restored.identity,z.bank.identity)
        self.assertEqual(len({form for k in restored.skills for form in k.forms}),28)
        with self.assertRaises(ValueError):s.restore_bank(z.r,blob)
        blob["skills"][0]["factor"]="forged"
        with self.assertRaises(ValueError):s.restore_bank(z.r,blob,origin="synthetic")

    def test_autoregressive_fresh_vs_stale_and_all_controls(self):
        z=self.f
        for group in (0,1):
            case=z.sequence_case(120,group,65+group)
            e=s.assess(z.r,z.bank,case.boundary,case.observation,target=case.target)
            self.assertEqual(e.status,"counterfactual_sequence_acquired",e)
            self.assertEqual(e.tokens[6],case.target)
            self.assertEqual(e.exact,(False,)*6+(True,False))
            self.assertEqual(e.stops,("eos",)*8)
            tr=case.observation.traces
            self.assertEqual(tr[3].steps[0].window.identity,tr[6].steps[0].window.identity)
            self.assertIsNone(tr[5].steps[1].entry_id)
            self.assertIsNotNone(tr[6].steps[1].entry_id)
            self.assertEqual(tr[6].steps[1].source.token,tr[6].steps[0].winner)
            self.assertEqual(tr[6].steps[2].source.token,tr[6].steps[1].winner)

    def test_unseen_joint_classes_and_protected_retention(self):
        z=self.f;held=[z.sequence_case(120+i*8,0,60+i) for i in range(2)]
        protected=[z.sequence_case(136+i*8,0,62+i,protected=True) for i in range(2)]
        fresh=[z.sequence_case(152+i*8,1,64+i) for i in range(2)]
        result=s.evaluate_panel(z.r,z.bank,held,protected,fresh)
        self.assertEqual(result.status,"qualified_unseen_sequence_binding",result)
        self.assertTrue(all(e.exact[0] and e.exact[6] for e in result.protected))
        wrong=[replace(q,factors=held[0].factors) for q in fresh]
        self.assertEqual(s.evaluate_panel(z.r,z.bank,held,protected,wrong).status,"joint_class_leakage")
        duplicate=[fresh[0],fresh[0]]
        self.assertEqual(s.evaluate_panel(z.r,z.bank,held,protected,duplicate).status,"reused_form_or_source_boundary")

    def test_atomic_refusal_and_no_memory_no_skill(self):
        z=self.f;empty=s.initial_bank(z.r,tick=0,origin="synthetic")
        fit,held,protected,fresh,ch=z.panels(4,0,0,1)
        refused,r=s.acquire(z.r,empty,0,"new",[fit[0],fit[0]],held,protected,fresh,commit_chemistry=ch)
        self.assertIs(refused,empty);self.assertEqual(r.status,"nonindependent_atomic_panels")
        denied,r=s.acquire(z.r,z.bank,0,"factor-0-0",fit,held,protected,fresh,commit_chemistry=ch)
        self.assertIs(denied,z.bank);self.assertEqual(r.status,"atom_already_acquired")
        b=z.boundary(120);obs,target=z.observe(b,0,empty)
        ev=s.assess(z.r,empty,b,obs,target=target)
        self.assertEqual(ev.status,"adaptive_abstention_or_early_eos")
        self.assertTrue(all(q.tokens==(EOS,) for q in obs.traces))

    def test_forgeries_and_work(self):
        z=self.f
        for kind,expected in (("teacher","unmatched_autoregressive_chain"),("winner","choice_or_winner_mismatch"),
                              ("stop","non_native_stop"),("sham","sham_mismatch"),("wrong_choice","choice_or_winner_mismatch"),
                              ("nonlocal","nonlocal_matched_event_boundary")):
            with self.subTest(kind=kind):
                q=z.sequence_case(120,0,60,kind=kind)
                self.assertEqual(s.assess(z.r,z.bank,q.boundary,q.observation,target=q.target).status,expected)
        # No small mathematical impulse may be counted as activity when
        # it disappears at the actual FP32 cue seam.
        self.assertFalse(s.fp32_realizable(np.ones(64),np.full(64,1e-10)))
        self.assertTrue(s.fp32_realizable(np.ones(64),np.full(64,2**-10)))
        self.assertEqual(s.work_budget(s.Policy()),48)
        with self.assertRaisesRegex(ValueError,"work budget"):s.work_budget(replace(s.Policy(),max_work_ticks=47))


def native_smoke(*,full=False,raw=False):
    """Actual small Flat, actual VSA, actual native trial outcomes (not mock)."""
    import torch
    from test_v19_spiking_language import tiny_core
    from ziwago.core.sdr import CompositionalVSABPEEncoder
    from ziwago.organism import harmonic_native_probe as n
    from ziwago.organism import harmonic_skill_probe as npb
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)
        (p/"vocab.json").write_text(json.dumps({chr(97+i):i for i in range(9)}))
        (p/"merges.txt").write_text("#version: 0.2\n")
        core=tiny_core()
        core.vsa_encoder=CompositionalVSABPEEncoder(str(p/"vocab.json"),str(p/"merges.txt"),n_base=9)
        core._vec64_cache={};core.spiking_language_loop.ensure_tokens(list(range(9)))
        core.eos_token_id=8;core.life.cfg.ticks_per_token=1
        r=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id="small-flat-nine",module_to_zone=(0,1)*4)
        # Explicit controlled cyclic role prior, made from actual encoder
        # sparse rows; no claim that a linguistic role was acquired.
        table=core.vsa_encoder.compile_harmonic_microzones(list(range(8)))
        def pair(label,bins):
            return a.h.PairBatch(tuple(f"{label}-{i}" for i in range(len(bins))),
                       bins,a.h.shift_bins(bins,np.full(8,3)),np.ones(bins.shape[:2],bool))
        law=a.qualify_role_transport(a.RolePairEvidence(r.owner,(0,)*4,pair("fit",table.bins[:4])),
                                     a.RolePairEvidence(r.owner,(0,)*4,pair("held",table.bins[4:])))
        def ch():return a.capture_native_chemistry(core.chemistry,r.zones,owner_id=r.owner)
        state=a.initial_resonance(r.geometry,ch());bank=s.initial_bank(r,tick=ch().tick)
        attempts=[];acquisitions=[];raw_atomic=[];b=None;start_tick=ch().tick
        def advance(source,initial):
            nonlocal state,b
            pre=ch();cue=core.vsa_encoder.project_token_to_cortex(source).float()
            out=core.life.present(core,cue,plastic_override=False,hippocampal_learning_override=False,
                              dwell_refractory_continuation=False,capture_refractory_dwell=False,stop_on_zonal_event=False)
            b=npb.capture_boundary(core,r,state,pre,out.zone_event_frames[-1],source,initial,law,(0,1),
                                   disposable=True)
            state,_=s.boundary_state(r,b)
        # Actual source clock advances between atomic attempts; each sweep
        # rolls back. The two skills have independent 2/2/2/1 panels.
        advance(0,1);advance(1,2)
        for phase in (0,1):
            rows=[]
            for i in range(7 if full else 1):
                source=i%7;initial=(i+1+phase)%7
                advance((source+3)%7,source);advance(source,initial)
                anchor=capture_native_checkpoint(core)
                status,ctx,sweep=npb.collect_atomic(core,r,bank,b,(phase,0),disposable=True,max_work_ticks=24)
                assert anchor==capture_native_checkpoint(core)
                target=(phase+1) if i not in (4,5) else 4
                evidence=None if sweep is None else t.assess_sweep(r,sweep,target=target,policy=bank.atlas.threshold_policy)
                attempts.append(dict(address=[phase,0],panel=("fit" if i<2 else "held" if i<4 else "protected" if i<6 else "fresh"),
                    form=b.form,source_tick=b.post.tick,status=status,target=target,
                    sweep_status=None if evidence is None else evidence.status,
                    raw_arms=0 if sweep is None else len(sweep.samples)*4,
                    rollback=True))
                if raw:
                    raw_atomic.append(dict(boundary=t._json_data(b),
                        context=None if ctx is None else t._json_data(ctx),
                        sweep=None if sweep is None else t.export_sweep_receipt(r,sweep,policy=bank.atlas.threshold_policy)))
                if sweep is not None and sweep.samples:
                    rows.append(s.AtomicCase(b,x.ContextCase(ctx,t.LearningCase(sweep,target))))
            if full:
                advance(5,6);advance(6,5)
                before=bank
                if len(rows)==7:
                    anchor=capture_native_checkpoint(core)
                    bank,receipt=npb.acquire_native(core,r,bank,phase,f"controlled-factor-{phase}",
                         rows[:2],rows[2:4],rows[4:6],rows[6],disposable=True)
                    assert anchor==capture_native_checkpoint(core)
                    acquisitions.append(dict(phase=phase,status=receipt.status,atlas_status=receipt.atlas_status,
                                      plasticity_status=receipt.plasticity_status,complete_cases=len(rows),
                                      bank_changed=before.identity!=bank.identity))
                else:
                    acquisitions.append(dict(phase=phase,status="incomplete_native_panels",
                                      complete_cases=len(rows),bank_changed=False))
        # Evaluation occurs at a later actual clock, never at the commit tick.
        advance(7,0);advance(0,7)
        anchor=capture_native_checkpoint(core)
        try:
            npb.collect_sequence(core,r,replace(bank,policy=replace(bank.policy,max_work_ticks=47)),b,disposable=True)
        except ValueError as exc:
            assert "work budget" in str(exc)
        else:raise AssertionError("budget was not refused")
        assert anchor==capture_native_checkpoint(core)
        obs=npb.collect_sequence(core,r,bank,b,disposable=True)
        assert anchor==capture_native_checkpoint(core)
        assert obs.traces[0].identity==obs.traces[1].identity
        if not bank.skills:
            assert all(q.tokens==obs.traces[0].tokens for q in obs.traces)
            assert all(st.entry_id is None and st.dose_id is None for q in obs.traces for st in q.steps)
        target=(1,8);e=s.assess(r,bank,b,obs,target=target)
        if not bank.skills:
            assert e.status in ("adaptive_abstention_or_early_eos","chemistry_or_phase_closed"),e.status
        receipt=dict(origin="native",organism="actual small CPU Flat",registered_vocabulary=list(b.vocabulary),
                    atomic_attempts=attempts,acquisition_gates=acquisitions,qualified_atomic_skills=len(bank.skills),
                    sequence_status=e.status,sequence_tokens=[list(q.tokens) for q in obs.traces],
                    raw_free_outputs=["".join(chr(97+i) if i!=8 else "<EOS>" for i in q.tokens) for q in obs.traces],
                    arm_order=list(s.ARMS),
                    stops=[q.stop for q in obs.traces],actual_sequence_ticks=sum(len(q.steps) for q in obs.traces),
                    full_rollback=True,budget_refused=True,sham_exact=True,
                    qualification_of_unseen_native_pairs=False,
                    source_ticks=b.post.tick-start_tick,
                    total_observed_ticks=b.post.tick-start_tick+sum(q["raw_arms"] for q in attempts)+sum(len(q.steps) for q in obs.traces))
        if raw:
            receipt.update(raw_atomic_trials=raw_atomic,raw_sequence=t._json_data(obs),
                           sequence_boundary=t._json_data(b),bank=s.export_bank(r,bank))
        return receipt


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeSkillBindingTests(unittest.TestCase):
    def test_actual_native_acquisition_attempts_and_free_sequence(self):
        receipt=native_smoke()
        self.assertEqual(len(receipt["atomic_attempts"]),2)
        self.assertEqual(receipt["qualified_atomic_skills"],0)
        self.assertTrue(receipt["full_rollback"])
        self.assertTrue(receipt["sham_exact"])


if __name__=="__main__":unittest.main()
