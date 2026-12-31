"""HMT-5 context/partition contracts and native prior-frame bridge."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ziwago.core import contextual_harmonic_atlas as x
from ziwago.core import threshold_harmonic_plasticity as t
from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from test_native_causal_resonance import setup
from test_adaptive_harmonic_morphogenesis import chemistry,role_law
from test_threshold_harmonic_plasticity import make_sweep


class Fixture:
    def __init__(self,seed=42):
        self.r,_,before,after,_,_=setup(seed)
        self.b1=before.terms[-1].bins.copy()
        self.b2=after.terms[-1].bins.copy()
        self.law=role_law(np.random.default_rng(seed+1),np.full(8,3))

    def case(self,tick,context=0,threshold=.125,kind="onset",target=10,*,policy=t.ThresholdPolicy(),action_index=1):
        r=self.r
        b1,b2=self.b1.copy(),self.b2.copy()
        # Independent subspace transformation, leave action module 2 exactly
        # unchanged; all cases use actual reproduced HMT-2 transitions.
        for b in (b1,b2):
            b[0]=(b[0].astype(int)+context)%256
            b[1]=(b[1].astype(int)+context)%256
        c0=chemistry(tick-2,float(tick-2))
        init=a.initial_resonance(r.geometry,c0)
        c1=chemistry(tick-1,float(tick-1));c2=chemistry(tick,float(tick))
        state,_=a.advance_resonance(init,a.ResonanceEvent(f"prior-{tick}",tick-1,float(tick-1),
          np.full(8,a.ACTIVE),b1,r.owner),c0)
        after,receipt=a.advance_resonance(state,a.ResonanceEvent(f"case-{tick}",tick,float(tick),
          np.full(8,a.ACTIVE),b2,r.owner),c1,law=self.law,modules=(2,))
        q=h.transport_actions(r,state,after,receipt,max_native_norm=1.)[action_index]
        s=make_sweep(r,q,threshold=threshold,kind=kind,target=target,policy=policy)
        z=q.zone;other=z+1
        counts=np.zeros(8,dtype=int);counts[z]=1;counts[other]=2
        tags=np.array([z,other,-1,-2])
        f=h.EventFrame(tick,(z,other),counts,tags,(tags!=-1).astype(float),
                         "awake","prior-chem","prior-events")
        ctx=x.capture_context(r,state,after,receipt,q,c2,f,s.samples[0].probe.base.cue,
                              anchor_sha=s.anchor_sha,origin="synthetic")
        return x.ContextCase(ctx,t.LearningCase(s,target))

    def panel(self,start=2,context=0,threshold=.125,protect=(0,0),*,held_context=None,action_index=1):
        def case(i,c=context,mode="onset"):
            return self.case(start+2*i,c,threshold,mode,action_index=action_index)
        return ([case(0),case(1)],[case(2,context if held_context is None else held_context),
                                   case(3,context if held_context is None else held_context)],
                [case(4,protect[0],"protected"),case(5,protect[1],"protected")],
                case(6),chemistry(start+14,float(start+14)))


def sequence_fixture(atlas,case,read,*,second_gain=.02,kind="ok"):
    s=case.learning.sweep
    first=next(z.probe for z in s.samples if z.fraction==read.gain)
    nxt=[]
    for i,prev in enumerate((first.base,first.sham,first.plus,first.minus)):
        tags=np.array([case.context.module,-1,-2,case.context.module])
        cnt=np.zeros(8,dtype=int);cnt[case.context.module]=2
        active=(case.context.module,)
        if kind=="eventless" and i==2:
            tags[:]=-2;cnt[:]=0
        if kind=="boundary" and i==2:
            tags[0]=-1
        f=h.EventFrame(prev.frames[-1].tick+1,active,cnt,tags,(tags!=-1).astype(float),
                         "awake","chem","next")
        scores=np.array([.1,.2,-.4]);scores[0]+=second_gain if i==2 else 0.
        cue=np.arange(64,dtype=float)/64
        if kind=="wrong_cue" and i==2:
            cue[0]+=.01
        nxt.append(h.Arm("bad" if kind=="broken_chain" and i==2 else prev.end_sha,
                        "same-next" if i<=1 else f"next-{i}",s.anchor_sha,cue,
                        prev.vocabulary,scores,(f,)))
    return x.RecurrentProbe(case.context.identity,atlas.identity,read.entry_id,first,tuple(nxt))


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.f=Fixture();self.r=self.f.r
        self.atlas=x.initial_atlas(self.r,tick=0,origin="synthetic")

    def consolidate(self,atlas=None,**kw):
        return x.consolidate_atlas(self.r,atlas or self.atlas,*self.f.panel(**kw))

    def test_context_retains_independent_harmonic_planes(self):
        a0=self.f.case(2,0)
        a1=self.f.case(4,0)
        b=self.f.case(6,64)
        np.testing.assert_array_equal(a0.learning.sweep.action.harmonic_delta,b.learning.sweep.action.harmonic_delta)
        d=x.context_distance(self.r,a0.context,b.context)
        self.assertGreater(d.harmonic,0.)
        self.assertEqual(d.cue,0.)
        self.assertEqual(d.events,0.)
        self.assertEqual(x.context_distance(self.r,a0.context,a1.context).value,0.)
        back=x.context_distance(self.r,b.context,a0.context)
        self.assertEqual(d.value,back.value)
        c=self.f.case(8,128)
        self.assertLessEqual(x.context_distance(self.r,a0.context,c.context).value,
            d.value+x.context_distance(self.r,b.context,c.context).value+1e-14)
        stale=replace(a0.context,status=(0,)*2+a0.context.status[2:])
        self.assertEqual(x.context_distance(self.r,a0.context,stale).status,"different_event_regime")

    def test_context_birth_and_distinct_gains(self):
        first,rec=self.consolidate()
        self.assertEqual(rec.status,"born")
        self.assertEqual(len(first.slots[9]),1)
        second,rec2=self.consolidate(first,start=18,context=64,threshold=.0625,protect=(0,64))
        self.assertEqual(rec2.status,"born")
        self.assertEqual(len(second.slots[9]),2)
        qa=self.f.case(34,0);qb=self.f.case(36,64)
        ra=x.retrieve(self.r,second,qa.context,qa.learning.sweep.action,origin="synthetic")
        rb=x.retrieve(self.r,second,qb.context,qb.learning.sweep.action,origin="synthetic")
        self.assertEqual((ra.status,rb.status),("candidate_for_reprobe",)*2)
        self.assertEqual((ra.gain,rb.gain),(.125,.0625))
        self.assertNotEqual(ra.entry_id,rb.entry_id)
        self.assertEqual(first.slots[9][0].plasticity.identity,
            next(e for e in second.slots[9] if e.entry_id==ra.entry_id).plasticity.identity)

    def test_refuse_held_context_and_protected_gap(self):
        denied,rec=self.consolidate(held_context=64)
        self.assertIs(denied,self.atlas)
        self.assertEqual(rec.status,"held_context_outside_radius")
        first,_=self.consolidate()
        denied,rec=self.consolidate(first,start=18,context=64,protect=(64,64))
        self.assertIs(denied,first)
        self.assertEqual(rec.status,"incumbent_context_unprotected")
        denied,rec=self.consolidate(first,start=18,context=64,protect=(0,64),held_context=0)
        self.assertIs(denied,first)
        self.assertEqual(rec.status,"cross_context_panel")

    def test_renewal_and_capacity_no_eviction(self):
        first,_=self.consolidate()
        renewed,r=self.consolidate(first,start=18)
        self.assertEqual(r.status,"renewed");self.assertEqual(len(renewed.slots[9]),1)
        self.assertEqual(first.slots[9][0].prototype.identity,renewed.slots[9][0].prototype.identity)
        limited=x.initial_atlas(self.r,tick=0,origin="synthetic",
                                  policy=x.AtlasPolicy(capacity_per_plane=1))
        first,_=self.consolidate(limited)
        denied,r=self.consolidate(first,start=18,context=64,protect=(0,64))
        self.assertEqual(r.status,"context_capacity");self.assertIs(denied,first)

    def test_query_unknown_missing_origin_and_integrity(self):
        first,_=self.consolidate()
        q=self.f.case(18,64);act=q.learning.sweep.action
        self.assertEqual(x.retrieve(self.r,first,q.context,act,origin="synthetic").status,"unknown_context")
        self.assertEqual(x.retrieve(self.r,first,q.context,act).status,"mixed_origin")
        qa=self.f.case(20,0);act=qa.learning.sweep.action
        c=replace(qa.context,pair_error=np.ones((8,4))*1e-5)
        self.assertEqual(x.retrieve(self.r,first,c,act,origin="synthetic").status,"insufficient_context")
        with self.assertRaises(ValueError):
            x.retrieve(self.r,first,replace(qa.context,action_id="wrong"),act,origin="synthetic")
        with self.assertRaises(ValueError):
            x.consolidate_atlas(self.r,self.atlas,
                 [replace(q,context=replace(q.context,anchor_sha="wrong"))]*2,
                 *self.f.panel()[1:])

    def test_overlap_refused_and_small_unseen_query_covered(self):
        broad=x.initial_atlas(self.r,tick=0,origin="synthetic",
               policy=x.AtlasPolicy(radius_slack=.13,max_radius=.3))
        first,_=self.consolidate(broad)
        denied,rep=self.consolidate(first,start=18,context=128,protect=(0,128))
        self.assertIs(denied,first);self.assertEqual(rep.status,"context_overlap")
        narrow,_=self.consolidate()
        qa=self.f.case(18,0);cue=qa.context.cue.copy();cue[0]+=.001
        query=replace(qa.context,cue=cue)
        read=x.retrieve(self.r,narrow,query,qa.learning.sweep.action,origin="synthetic")
        self.assertEqual(read.status,"candidate_for_reprobe")
        self.assertGreater(read.distance,0.)
        self.assertLess(read.distance,narrow.slots[9][0].radius)

    def test_atlas_snapshot_roundtrip_and_tamper(self):
        first,_=self.consolidate()
        second,_=self.consolidate(first,start=18,context=64,threshold=.0625,protect=(0,64))
        payload=json.loads(json.dumps(x.export_atlas(self.r,second)))
        recovered=x.restore_atlas(self.r,payload,origin="synthetic")
        self.assertEqual(recovered.identity,second.identity)
        with self.assertRaises(ValueError):
            x.restore_atlas(self.r,payload)
        payload["slots"][9][0]["radius"]*=2
        with self.assertRaises(ValueError):
            x.restore_atlas(self.r,payload,origin="synthetic")

    def test_recurrent_two_window_contract_and_negative(self):
        first,_=self.consolidate()
        q=self.f.case(18);act=q.learning.sweep.action
        read=x.retrieve(self.r,first,q.context,act,origin="synthetic")
        for kind,gain,expected in (("ok",.02,"positive_recurrent_response"),
            ("ok",0.,"continuation_retained"),("ok",-.02,"continuation_harm"),
            ("eventless",.02,"continuation_eventless"),("boundary",.02,"continuation_event_boundary"),
            ("broken_chain",.02,"unmatched_continuation"),("wrong_cue",.02,"unmatched_continuation")):
            with self.subTest(kind=kind,gain=gain):
                p=sequence_fixture(first,q,read,second_gain=gain,kind=kind)
                e=x.assess_recurrence(self.r,first,q.context,act,read,p,target=10,continuation_target=10)
                self.assertEqual(e.status,expected)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeAtlasTests(unittest.TestCase):
    def test_actual_prior_mesh_context(self):
        import torch
        from test_v19_spiking_language import tiny_core
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        from ziwago.organism import harmonic_native_probe as n
        from ziwago.organism import harmonic_atlas_probe as na
        from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/"vocab.json").write_text(json.dumps({"a":0,"b":1,"c":2,"ab":3}))
            (p/"merges.txt").write_text("#version: 0.2\na b\n")
            core=tiny_core()
            core.vsa_encoder=CompositionalVSABPEEncoder(str(p/"vocab.json"),str(p/"merges.txt"),n_base=3)
            core._vec64_cache={}
            core.spiking_language_loop.ensure_tokens([0,1,2])
            core.life.cfg.ticks_per_token=1
            r=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id="small-flat",
                                 module_to_zone=(0,1)*4)
            cue=core.vsa_encoder.project_token_to_cortex(1).float()
            table=core.vsa_encoder.compile_harmonic_microzones([0,1])
            law=replace(role_law(np.random.default_rng(42),np.full(8,3)),owner_id=r.owner)
            def chem():
                return a.capture_native_chemistry(core.chemistry,r.zones,owner_id=r.owner)
            def advance():
                return core.life.present(core,cue,plastic_override=False,
                    hippocampal_learning_override=False,dwell_refractory_continuation=False,
                    capture_refractory_dwell=False,stop_on_zonal_event=False).zone_event_frames[-1]
            c0=chem();init=a.initial_resonance(r.geometry,c0)
            advance();c1=chem()
            before,_=a.advance_resonance(init,a.ResonanceEvent("native-sdr0",c1.tick,c1.time_ms,
                                       np.full(8,a.ACTIVE),table.bins[0],r.owner),c0)
            raw=advance();c2=chem()
            after,receipt=a.advance_resonance(before,a.ResonanceEvent("native-sdr1",c2.tick,c2.time_ms,
                                       np.full(8,a.ACTIVE),table.bins[1],r.owner),c1,law=law,modules=(0,))
            actions=h.transport_actions(r,before,after,receipt,max_native_norm=1.)
            self.assertTrue(actions)
            q=actions[0]
            anchor=capture_native_checkpoint(core)
            ctx=na.capture_context(core,r,before,after,receipt,q,raw,cue,disposable=True)
            self.assertEqual(ctx.origin,"native");self.assertEqual(ctx.tick,c2.tick)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            self.assertEqual(ctx.previous_frame.tick,c2.tick)
            with self.assertRaises(ValueError):
                na.capture_context(core,r,before,after,receipt,q,replace(raw,tick_id=raw.tick_id-1),cue,
                                   disposable=True)
            # Controlled representable action only for native two-window
            # rollback verification; no learned native atlas is fabricated.
            pair=np.array([.2,-.4])
            pair*=min(1.,.04*float(cue.norm())/np.linalg.norm(r.maps[0,0]@pair))
            control=h.PlaneAction(r.identity,r.owner,"controlled-two-window",c2.tick,
                                  0,0,r.zones[0],pair,r.maps[0,0]@pair,1.)
            with self.assertRaisesRegex(ValueError,"work budget"):
                na.run_two_window_probe(core,r,control,cue,cue,disposable=True,
                                        max_work_ticks=7,max_ticks_per_arm=1)
            first,continuation=na.run_two_window_probe(core,r,control,cue,cue,disposable=True,
                                          max_work_ticks=8,max_ticks_per_arm=1)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            self.assertEqual(first.base.identity,first.sham.identity)
            self.assertEqual(continuation[0].identity,continuation[1].identity)
            for p1,p2 in zip((first.base,first.sham,first.plus,first.minus),continuation):
                self.assertEqual(p1.end_sha,p2.start_sha)
                self.assertEqual(p2.frames[0].tick,c2.tick+2)
                self.assertTrue(np.array_equal(p2.cue,continuation[0].cue))
                self.assertEqual(p2.restored_sha,first.anchor_sha)



if __name__=="__main__":
    unittest.main()
