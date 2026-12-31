"""HMT-4 synthetic finite-boundary contracts and optional real native sweep."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ziwago.core import native_causal_resonance as h
from ziwago.core import threshold_harmonic_plasticity as t
from ziwago.core import adaptive_harmonic_morphogenesis as a
from test_native_causal_resonance import setup
from test_adaptive_harmonic_morphogenesis import chemistry


def make_sweep(receiver,action,*,threshold=.125,effect=.05,kind="onset",
               target=10,policy=t.ThresholdPolicy(),chem=None,anchor_override=None):
    """Explicit synthetic fixture; known hard event transfer and score law."""
    z=action.zone
    other=(z+1)%(max(receiver.zones)+1)
    cue=np.ones(64)/8
    chem=chem or chemistry(action.source_tick,float(action.source_tick),
                           owner_id=receiver.owner,zone_ids=receiver.zones)
    plan=t.plan_amplitudes(receiver,action,chem,cue_norm=float(np.linalg.norm(cue)),policy=policy)
    anchor=anchor_override or "anchor-"+action.source_id
    vocabulary=(10,11,12)
    def sample(f):
        q=t.scaled_action(receiver,action,f)
        # Controlled threshold on the actually realized receiver differential.
        drive=float(np.dot(q.native_delta,action.native_delta)/
                    np.dot(action.native_delta,action.native_delta))
        def arm(branch):
            sign=(0,0,1,-1)[branch]
            tags=np.array([other,-1,-2,-1])
            counts=np.zeros(max(receiver.zones)+1,dtype=int);counts[other]=2
            active=(z,other)
            scores=np.array([.1,.2,-.4])
            event=drive>=threshold-1e-12 and sign==1
            if kind=="mesh":
                counts[z]=1
            if kind in ("protected","retention_harm"):
                tags[1]=z;counts[z]=1
                if kind=="retention_harm" and sign==1:
                    scores[vocabulary.index(target)]-=abs(effect)
            elif kind=="eventless_protection":
                tags[:]=-1;counts[:]=0
            elif kind=="smooth":
                if sign==1:scores[vocabulary.index(target)]+=effect*f
                if sign==-1:scores[vocabulary.index(target)]-=effect*f
            elif event and not (kind=="nonpersistent" and f>=.5):
                tags[1]=z;counts[z]=1
                scores[vocabulary.index(target)]+=effect
                if kind=="steal":
                    tags[0]=z
                if kind=="route":
                    active=(z,other,(other+1)%len(counts))
                if kind=="nonlocal_spike":
                    counts[other]+=1
                if kind=="support_switch" and f>=.25:
                    tags[1]=-1;tags[3]=z
            if kind=="minus" and f>=threshold and sign==-1:
                tags[1]=z;counts[z]=1
            if kind=="reverse_gain" and f>=threshold and sign==-1:
                scores[vocabulary.index(target)]+=abs(effect)
            if kind=="no_local_exposure":
                active=(other,);counts[z]=0;tags[tags==z]=-1
            if kind=="sham" and branch==1:
                scores[0]+=.001
            if kind=="unstable_baseline" and f>=.25:
                scores[0]+=.001
            if kind=="sleep" and branch==2:
                phase="nrem"
            else:
                phase="awake"
            frame=h.EventFrame(action.source_tick+1,active,counts,tags,
                (tags!=-1).astype(float),phase,"chem","events")
            return h.Arm("start","same-end" if branch<=1 else f"end{branch}-{f}",
                         "wrong" if kind=="rollback" and branch==2 else anchor,
                         cue+sign*q.native_delta,vocabulary,scores,(frame,))
        p=h.Probe("synthetic",receiver.identity,q.identity,anchor,action.source_tick,
                  *(arm(i) for i in range(4)))
        return t.AmplitudeSample(f,p)
    return t.Sweep("synthetic",action,chem,float(np.linalg.norm(cue)),anchor,
                   tuple(sample(f) for f in plan.levels),plan.status)


def panels(receiver,action,*,start=2,threshold=.125,kind="onset",held_kind=None,
           held_effect=.05,protect_kind="protected",fresh_kind=None,policy=t.ThresholdPolicy()):
    def sample(i,mode,effect=.05):
        tick=start+2*i
        q=replace(action,source_id=f"case-{tick}",source_tick=tick)
        return t.LearningCase(make_sweep(receiver,q,threshold=threshold,effect=effect,
                                         kind=mode,policy=policy),10)
    fit=[sample(i,kind) for i in range(2)]
    held=[sample(i,held_kind or kind,held_effect) for i in range(2,4)]
    protected=[sample(i,protect_kind) for i in range(4,6)]
    fresh=sample(6,fresh_kind or kind)
    commit=chemistry(start+14,float(start+14),owner_id=receiver.owner,zone_ids=receiver.zones)
    return fit,held,protected,fresh,commit


class HMT4Tests(unittest.TestCase):
    def setUp(self):
        self.r,_,_,_,_,actions=setup()
        self.q=actions[1]
        self.policy=t.ThresholdPolicy()
        self.initial=t.initial_plasticity(self.r,tick=0,origin="synthetic")

    def assess(self,**kw):
        return t.assess_sweep(self.r,make_sweep(self.r,self.q,**kw),target=10)

    def test_chemistry_and_relative_norm_bound_ladder(self):
        c=chemistry(self.q.source_tick,float(self.q.source_tick))
        b=t.plan_amplitudes(self.r,self.q,c,cue_norm=1.)
        self.assertEqual(b.status,"ready")
        self.assertEqual(b.levels,(1/32,1/16,1/8,1/4,1/2))
        low=replace(c,atp=(.4,)*8,ado=(.1,)*8)
        less=t.plan_amplitudes(self.r,self.q,low,cue_norm=1.)
        self.assertLess(len(less.levels),len(b.levels))
        for change in (dict(awake=False),dict(ne=0.),dict(ado=(1.,)*8)):
            r=t.plan_amplitudes(self.r,self.q,replace(c,**change),cue_norm=1.)
            self.assertEqual(r.status,"chemistry_closed");self.assertFalse(r.levels)
        narrow=t.plan_amplitudes(self.r,self.q,c,cue_norm=0.)
        self.assertEqual(narrow.status,"insufficient_amplitude_budget")
        with self.assertRaises(ValueError):
            t.plan_amplitudes(self.r,self.q,replace(c,tick=c.tick+1),cue_norm=1.)

    def test_threshold_bracket_and_mesh_onset(self):
        e=self.assess()
        self.assertEqual(e.status,"bracketed_threshold")
        self.assertEqual(e.bracket,(.0625,.125,.25))
        self.assertEqual(e.confirmed_levels,(.125,.25))
        self.assertEqual(e.levels[2].onset_kind,"spike_and_delivery")
        self.assertEqual(e.levels[2].local_support,((1,1),))
        self.assertAlmostEqual(e.levels[2].gain,.05)
        self.assertEqual(self.assess(kind="mesh").levels[2].onset_kind,"mesh_delivery")

    def test_no_interpolated_censored_or_unconfirmed_threshold(self):
        self.assertEqual(self.assess(threshold=.03125).status,"left_censored")
        self.assertEqual(self.assess(threshold=.5).status,"unconfirmed_onset")
        self.assertEqual(self.assess(threshold=1.).status,"no_threshold_observed")
        self.assertEqual(self.assess(kind="nonpersistent").status,"nonpersistent_threshold")
        self.assertEqual(self.assess(kind="support_switch").status,"nonpersistent_threshold")

    def test_negative_event_boundaries_and_direction(self):
        cases={"steal":"nonlocal_event_boundary","route":"route_or_shape_boundary",
               "minus":"minus_event_boundary","nonlocal_spike":"nonlocal_spike_boundary",
               "reverse_gain":"onset_without_directional_gain","sleep":"not_awake",
               "no_local_exposure":"unexposed","sham":"sham_mismatch",
               "rollback":"unmatched_clock_or_rollback","smooth":"gain_without_onset"}
        for k,level_status in cases.items():
            with self.subTest(k=k):
                e=self.assess(kind=k)
                self.assertFalse(e.confirmed_levels)
                self.assertIn(level_status,[x.status for x in e.levels])
        e=self.assess(effect=-.05)
        self.assertFalse(e.confirmed_levels)
        self.assertIn("onset_without_directional_gain",[x.status for x in e.levels])

    def test_complete_same_anchor_baseline_and_exact_delta(self):
        s=make_sweep(self.r,self.q)
        for edited in (replace(s,samples=s.samples[:-1]),
                       make_sweep(self.r,self.q,kind="unstable_baseline"),
                       replace(s,anchor_sha="different")):
            with self.assertRaises(ValueError):
                t.assess_sweep(self.r,edited,target=10)
        e=s.samples[2];p=e.probe
        wrong=replace(p.plus,cue=p.base.cue)
        ss=replace(s,samples=s.samples[:2]+(replace(e,probe=replace(p,plus=wrong)),)+s.samples[3:])
        out=t.assess_sweep(self.r,ss,target=10)
        self.assertEqual(out.levels[2].status,"unrealized_intervention")
        self.assertFalse(out.confirmed_levels)

    def test_raw_sweep_roundtrip_retains_exact_arm_evidence(self):
        s=make_sweep(self.r,self.q)
        expected=t.assess_sweep(self.r,s,target=10)
        payload=json.loads(json.dumps(t.export_sweep_receipt(self.r,s)))
        restored,policy=t.restore_sweep_receipt(self.r,payload,origin="synthetic")
        actual=t.assess_sweep(self.r,restored,target=10,policy=policy)
        self.assertEqual(expected,actual)
        with self.assertRaises(ValueError):
            t.restore_sweep_receipt(self.r,payload)
        payload["sweep"]["samples"][0]["probe"]["base"]["scores"][0]+=.01
        with self.assertRaises(ValueError):
            t.restore_sweep_receipt(self.r,payload,origin="synthetic")

    def test_atomic_local_plasticity_and_durable_readback(self):
        args=panels(self.r,self.q)
        new,rep=t.consolidate(self.r,self.initial,*args)
        self.assertEqual(rep.status,"potentiated")
        self.assertEqual(rep.old_gain,0.)
        self.assertEqual(rep.new_gain,.125)
        self.assertEqual(np.count_nonzero(new.gains),1)
        self.assertFalse(self.initial.gains.any())
        self.assertEqual(rep.state_after,new.identity)
        self.assertEqual(new.revision,1)
        payload=json.loads(json.dumps(t.export_engram_state(self.r,new)))
        loaded=t.restore_engram_state(self.r,payload,origin="synthetic")
        self.assertEqual(loaded.identity,new.identity)
        self.assertEqual(loaded.gains[2,1],.125)
        with self.assertRaises(ValueError):
            t.restore_engram_state(self.r,payload)
        payload["slots"][9]["gain"]=.25
        with self.assertRaises(ValueError):
            t.restore_engram_state(self.r,payload,origin="synthetic")

    def test_prospective_reactivation_target_free_exact_amplitude(self):
        new,_=t.consolidate(self.r,self.initial,*panels(self.r,self.q))
        q=replace(self.q,source_id="later",source_tick=new.tick+1)
        c=chemistry(q.source_tick,float(q.source_tick))
        read=t.prepare_reactivation(self.r,new,q,c,cue_norm=1.,origin="synthetic")
        self.assertEqual(read.status,"candidate_for_reprobe")
        np.testing.assert_array_equal(read.action.native_delta,q.native_delta*.125)
        self.assertEqual(t.prepare_reactivation(self.r,new,q,c,cue_norm=1.).status,"mixed_origin")
        anti=replace(q,harmonic_delta=-q.harmonic_delta,native_delta=-q.native_delta)
        self.assertEqual(t.prepare_reactivation(self.r,new,anti,c,cue_norm=1.,origin="synthetic").status,
                         "outside_directional_coverage")
        self.assertEqual(t.prepare_reactivation(self.r,new,q,replace(c,atp=(.01,)*8),
                         cue_norm=1.,origin="synthetic").status,"gain_outside_current_budget")
        late=replace(q,source_tick=new.tick+4097)
        self.assertEqual(t.prepare_reactivation(self.r,new,late,replace(c,tick=late.source_tick),
                         cue_norm=1.,origin="synthetic").status,"engram_expired")

    def test_refusals_do_not_mutate_state(self):
        cases=[(panels(self.r,self.q,held_effect=-.05),"fit_held_or_confirmation_refused"),
               (panels(self.r,self.q,fresh_kind="nonpersistent"),"fit_held_or_confirmation_refused"),
               (panels(self.r,self.q,protect_kind="retention_harm"),"no_safe_measured_update"),
               (panels(self.r,self.q,protect_kind="eventless_protection"),"no_safe_measured_update")]
        good=panels(self.r,self.q)
        fit,held,protected,fresh,c=good
        cases.extend([((fit,fit,protected,fresh,c),"reused_or_stale_evidence"),
                      ((fit,held,protected,fresh,replace(c,f_mod=0.)),"plasticity_closed"),
                      ((fit,held,protected,fresh,replace(c,tick=c.tick-2)),"nonprospective_confirmation")])
        for args,expected in cases:
            with self.subTest(expected=expected):
                new,rep=t.consolidate(self.r,self.initial,*args)
                self.assertEqual(rep.status,expected)
                self.assertIs(new,self.initial)
                self.assertEqual(rep.state_before,rep.state_after)
        native=t.initial_plasticity(self.r,tick=0)
        new,rep=t.consolidate(self.r,native,*good)
        self.assertIs(new,native);self.assertEqual(rep.status,"mixed_origin")

    def test_metaplastic_step_and_no_common_level(self):
        args=panels(self.r,self.q,threshold=.25)
        new,rep=t.consolidate(self.r,self.initial,*args)
        self.assertIs(new,self.initial)
        self.assertEqual(rep.status,"no_safe_measured_update")
        self.assertIn((.25,"chemical_step_budget"),rep.level_refusals)
        fit,held,protected,fresh,c=panels(self.r,self.q,threshold=.25)
        fit2=[]
        for case in fit:
            chem=replace(case.sweep.chemistry,atp=(.5,)*8)
            fit2.append(t.LearningCase(make_sweep(self.r,case.sweep.action,threshold=.0625,chem=chem),10))
        new,rep=t.consolidate(self.r,self.initial,fit2,held,protected,fresh,c)
        self.assertIs(new,self.initial);self.assertEqual(rep.status,"no_common_measured_amplitude")

    def test_economize_potentiate_renew_with_incumbent_observations(self):
        state,_=t.consolidate(self.r,self.initial,*panels(self.r,self.q))
        newer,rep=t.consolidate(self.r,state,*panels(self.r,self.q,start=18,threshold=.0625))
        self.assertEqual(rep.status,"economized");self.assertEqual(rep.new_gain,.0625)
        self.assertEqual(newer.revision,2)
        direct,rep=t.consolidate(self.r,state,*panels(self.r,self.q,start=18,threshold=.25))
        self.assertEqual(rep.status,"potentiated");self.assertEqual(rep.new_gain,.25)
        renewed,rep=t.consolidate(self.r,state,*panels(self.r,self.q,start=18))
        self.assertEqual(rep.status,"renewed");self.assertEqual(rep.new_gain,.125)
        self.assertEqual(renewed.slots[9].confirmations,2)
        again,rep=t.consolidate(self.r,state,*panels(self.r,self.q))
        self.assertIs(again,state);self.assertIn(rep.status,("stale_consolidation","reused_or_stale_evidence"))
        self.assertNotEqual(direct.identity,state.identity)


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeHMT4Tests(unittest.TestCase):
    def test_real_small_flat_target_free_sweep(self):
        import torch
        from test_v19_spiking_language import tiny_core
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        from ziwago.organism import harmonic_native_probe as n
        from ziwago.organism import harmonic_threshold_probe as nt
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
            # A representable physical probe, not the previously too-small
            # FP32 increment. Below we independently require rejection of
            # deliberately sub-resolution increments before physical work.
            pair=np.array([.2,-.4])
            q=h.PlaneAction(r.identity,r.owner,"fixture-hmt4",core.chemistry.tick,0,0,0,
                             pair,r.maps[0,0]@pair,1.)
            policy=t.ThresholdPolicy(levels=(1/32,1/16,1/8))
            anchor=capture_native_checkpoint(core)
            tiny=replace(q,harmonic_delta=q.harmonic_delta*1e-5,
                         native_delta=q.native_delta*1e-5)
            with self.assertRaisesRegex(ValueError,"device precision"):
                nt.collect_sweep(core,r,tiny,cue,disposable=True,policy=policy,max_work_ticks=12)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            with self.assertRaises(ValueError):
                nt.collect_sweep(core,r,q,cue,disposable=True,policy=policy,max_work_ticks=11)
            sweep=nt.collect_sweep(core,r,q,cue,disposable=True,policy=policy,
                                   max_work_ticks=12,max_ticks_per_arm=1)
            self.assertEqual(anchor,capture_native_checkpoint(core))
            self.assertEqual(sweep.origin,"native")
            self.assertEqual(len(sweep.samples),3)
            evidence=t.assess_sweep(r,sweep,target=1,policy=policy)
            self.assertEqual(len(evidence.levels),3)
            self.assertTrue(all(x.margins is not None for x in evidence.levels))
            self.assertTrue(all(x.probe.origin=="native" for x in sweep.samples))
            self.assertTrue(all(x.probe.anchor_sha==sweep.anchor_sha for x in sweep.samples))
            # Random organism may never cross a helpful local boundary.
            # Do not assert fabricated positive qualification.


if __name__=="__main__":
    unittest.main()
