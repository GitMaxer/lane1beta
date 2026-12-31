"""HMT-3 math/negative evidence contracts; optional actual Flat adapter test."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from test_adaptive_harmonic_morphogenesis import random_bins, chemistry, role_law


def setup(seed=42, owner="synthetic-owner", zones=tuple(range(8)), start=0):
    rng=np.random.default_rng(seed)
    g=a.HarmonicGeometry.fixed().replace(2,1,7)
    w=rng.normal(size=(64,2048)).astype(np.float32)/np.float32(40**.5)
    r=h.build_receiver(g,w,owner=owner,zones=zones)
    c=chemistry(start,float(start),owner_id=owner,zone_ids=zones)
    initial=a.initial_resonance(g,c,capacity=2)
    bins=random_bins(rng,3)
    state,_=a.advance_resonance(initial,a.ResonanceEvent("first",start+1,float(start+1),
                np.full(8,a.ACTIVE),bins[0],owner),c)
    law=role_law(rng,np.full(8,3))
    if owner!="synthetic-owner":
        law=replace(law,owner_id=owner)
    after,receipt=a.advance_resonance(state,a.ResonanceEvent("next",start+2,float(start+2),
                np.full(8,a.ACTIVE),bins[1],owner),
                chemistry(start+1,float(start+1),owner_id=owner,zone_ids=zones),
                law=law,modules=(2,))
    actions=h.transport_actions(r,state,after,receipt,max_native_norm=1.)
    return r,w,state,after,receipt,actions


def make_probe(receiver,action,*,effect=.05,even=0.,kind="ok",target=10,anchor=None):
    """Explicit synthetic fixture; no Flat/Cortex/Mesh execution."""
    anchor=anchor or "anchor-"+action.source_id
    base=np.ones(64)/8
    vocab=(10,11,12)
    z=action.zone
    counts=np.zeros(max(receiver.zones)+1,dtype=int)
    counts[z]=1
    tags=np.array([z,-1,-2, z])
    active=(z,)
    if kind=="missing":
        counts[z]=0;tags[:]=-1;active=()
    elif kind=="silence":
        counts[z]=0;tags[:]=-1
    elif kind=="recurrence":
        tags[:]=-2
    elif kind=="decoy":
        other=(z+1)%len(counts)
        counts[other]=2;tags[:]=other;active=tuple(sorted((z,other)))
    def frame(branch):
        local_tags=tags.copy()
        local_active=active
        if kind=="boundary" and branch==2:
            local_tags[0]=-2
        if kind=="route" and branch==2:
            local_active=tuple(sorted((*active,(z+1)%len(counts))))
        phase="nrem" if kind=="sleep" else "awake"
        return h.EventFrame(action.source_tick+1,local_active,counts,local_tags,
                            (local_tags!=-1).astype(float),phase,"chem","events")
    def arm(branch):
        sign=(0,0,1,-1)[branch]
        scores=np.array([.1,.2,-1.])
        scores[vocab.index(target)]+=sign*effect+abs(sign)*even
        if branch==1 and kind=="sham":
            scores[0]+=.001
        if branch==2 and kind=="rival":
            scores[2]=.4
        if kind=="tie":
            scores[2]=scores[1]
        cue=base+sign*action.native_delta
        if branch==2 and kind=="erased":
            cue=base.copy()
        return h.Arm("start","same-end" if branch<=1 else f"end{branch}",
                    "wrong" if branch==2 and kind=="rollback" else anchor,
                    cue,vocab,scores,(frame(branch),))
    return h.Probe("synthetic",receiver.identity,action.identity,anchor,action.source_tick,
                   *(arm(i) for i in range(4)))


class HMT3Tests(unittest.TestCase):
    def setUp(self):
        self.r,self.w,self.before,self.after,self.receipt,self.actions=setup()
        self.action=self.actions[1]

    def test_exact_receiver_restriction(self):
        r,w=self.r,self.w
        rng=np.random.default_rng(4)
        for m in range(8):
            b=a._basis(r.geometry.frequencies[m]).reshape(256,8)
            np.testing.assert_allclose(b.T@b,np.eye(8),rtol=0,atol=3e-15)
            for p in range(4):
                pair=rng.normal(size=2)
                source=np.zeros(2048)
                source[m*256:(m+1)*256]=b[:,2*p:2*p+2]@pair
                np.testing.assert_allclose(r.maps[m,p]@pair,w@source,atol=2e-15,rtol=0)
                recovered=b.T@source[m*256:(m+1)*256]
                recovered[2*p:2*p+2]-=pair
                self.assertLess(np.linalg.norm(recovered),3e-15)

    def test_frozen_gain_decomposition_and_cap(self):
        self.assertEqual(len(self.actions),4)
        self.assertEqual({q.module for q in self.actions},{2})
        effect=(self.r.geometry.rotate(self.before.coordinates,self.receipt.transport)
                - self.before.coordinates)*((1-np.asarray(self.receipt.injection))
                                             *np.asarray(self.receipt.decay))[:,None]
        np.testing.assert_allclose(np.concatenate([q.harmonic_delta/q.scale for q in self.actions]),
                                   effect[2],atol=2e-15,rtol=0)
        capped=h.transport_actions(self.r,self.before,self.after,self.receipt,max_native_norm=.0001)
        self.assertTrue(all(np.linalg.norm(q.native_delta)<=.0001+1e-15 for q in capped))
        for q in capped:
            h.validate_action(self.r,q)


    def test_closed_chemistry_and_null_receiver_do_not_emit_actions(self):
        c=chemistry(self.before.tick,self.before.time_ms,ne=0.)
        event=a.ResonanceEvent("closed",self.before.tick+1,self.before.time_ms+1.,
                              np.full(8,a.ACTIVE),random_bins(np.random.default_rng(12),1)[0],
                              self.r.owner)
        law=role_law(np.random.default_rng(19),np.full(8,3))
        state,receipt=a.advance_resonance(self.before,event,c,law=law,modules=(2,))
        self.assertEqual(receipt.transport_status[2],"chemistry_closed")
        self.assertEqual(h.transport_actions(self.r,self.before,state,receipt,
                                             max_native_norm=1.),())
        null=h.build_receiver(self.r.geometry,np.zeros_like(self.w),owner=self.r.owner,zones=self.r.zones)
        self.assertEqual(h.transport_actions(null,self.before,self.after,self.receipt,
                                             max_native_norm=1.),())

    def test_reject_stale_migrated_and_wrong_projection(self):
        with self.assertRaises(ValueError):
            h.transport_actions(self.r,self.before,self.after,replace(self.receipt,tick=1),max_native_norm=1.)
        with self.assertRaises(ValueError):
            h.transport_actions(self.r,self.before,replace(self.after,coordinates=np.zeros((8,8))),
                                self.receipt,max_native_norm=1.)
        other=h.build_receiver(self.r.geometry,self.w+1.,owner=self.r.owner,zones=self.r.zones)
        with self.assertRaises(ValueError):
            h.validate_action(other,self.action)
        with self.assertRaises(ValueError):
            h.validate_action(self.r,replace(self.action, native_delta=self.action.native_delta+1.))

    def test_symmetric_matched_credit(self):
        p=make_probe(self.r,self.action)
        s=h.assess_probe(self.r,self.action,p,target=10)
        self.assertEqual(s.status,"qualified")
        self.assertEqual(s.local_ticks,(self.action.source_tick+1,))
        self.assertAlmostEqual(s.odd,.05)
        self.assertAlmostEqual(s.curvature,0.)
        self.assertEqual(s.origin,"synthetic")

    def test_negative_event_evidence_is_never_credit(self):
        for kind,expected in (("missing","unexposed"),("silence","observed_silence"),
             ("recurrence","recurrence_only"),("decoy","no_local_delivery"),
             ("boundary","event_boundary"),("route","event_boundary"),
             ("sleep","not_awake"),("rival","rival_boundary"),("tie","rival_boundary"),("sham","sham_mismatch"),
             ("erased","unrealized_intervention"),("rollback","unmatched_clock_or_rollback")):
            with self.subTest(kind=kind):
                s=h.assess_probe(self.r,self.action,make_probe(self.r,self.action,kind=kind),target=10)
                self.assertEqual(s.status,expected)
                self.assertFalse(s.protected_ok)

    def test_even_or_adverse_response_not_directional_credit(self):
        for effect,even,expected in ((.05,.05,"nonlocal_response"),(-.05,0,"no_positive_credit"),
                                     (0,0,"no_positive_credit")):
            with self.subTest(effect=effect,even=even):
                s=h.assess_probe(self.r,self.action,make_probe(self.r,self.action,effect=effect,even=even),target=10)
                self.assertEqual(s.status,expected)

    def test_invalid_frame_tags(self):
        f=make_probe(self.r,self.action).base.frames[0]
        with self.assertRaises(ValueError):
            replace(f,active_zones=())
        with self.assertRaises(ValueError):
            replace(f,activity=np.zeros_like(f.activity))

    def panels(self,held_effect=.05,protected_effect=0.):
        def trial(i,effect):
            q=replace(self.action,source_id=f"case{i}",source_tick=i+2)
            return h.Trial(q,make_probe(self.r,q,effect=effect),10)
        return ([trial(i,.05) for i in range(2)],
                [trial(i,held_effect) for i in range(2,4)],
                [trial(i,protected_effect) for i in range(4,6)])

    def test_prospective_one_plane_only(self):
        candidate=replace(self.action,source_tick=10,source_id="future")
        panels=self.panels()
        denied=h.route_credit(self.r,candidate,*panels,target=10)
        self.assertEqual(denied.status,"unmatched_evidence") # synthetic cannot authorize native
        route=h.route_credit(self.r,candidate,*panels,target=10,origin="synthetic")
        self.assertEqual(route.status,"candidate_for_reprobe")
        self.assertEqual(np.count_nonzero(route.routing),1)
        self.assertEqual(route.routing[candidate.module,candidate.plane],1.)
        self.assertAlmostEqual(route.min_observed_gain,.05)
        np.testing.assert_array_equal(route.native_delta,candidate.native_delta)

    def test_protection_held_reuse_and_direction(self):
        q=replace(self.action,source_tick=10,source_id="future")
        def route(candidate,panels,policy=h.CreditPolicy()):
            rr=h.route_credit(self.r,candidate,*panels,target=10,origin="synthetic",policy=policy)
            self.assertFalse(rr.routing.any());self.assertFalse(rr.native_delta.any())
            return rr.status
        self.assertEqual(route(q,self.panels(held_effect=-.05)),"fit_or_held_refused")
        self.assertEqual(route(q,self.panels(protected_effect=-.01)),"protected_refused")
        fit,held,protected=self.panels()
        self.assertEqual(route(q,(fit,fit,protected)),"nonprospective_or_reused_evidence")
        self.assertEqual(route(replace(q,source_tick=2),(fit,held,protected)),
                         "nonprospective_or_reused_evidence")
        opposite=replace(q,harmonic_delta=-q.harmonic_delta,native_delta=-q.native_delta)
        self.assertEqual(route(opposite,(fit,held,protected)),"outside_directional_coverage")
        self.assertEqual(route(q,(fit,held,protected),h.CreditPolicy(min_gain=.1)),"fit_or_held_refused")


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch unavailable; native path not executed")
class NativeAdapterTests(unittest.TestCase):
    def test_actual_small_flat_four_arm_rollback(self):
        import torch
        from test_v19_spiking_language import tiny_core
        from ziwago.core.sdr import CompositionalVSABPEEncoder
        from ziwago.organism import harmonic_native_probe as n
        from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/"vocab.json").write_text(json.dumps({"a":0,"b":1,"c":2,"ab":3}))
            (p/"merges.txt").write_text("#version: 0.2\na b\n")
            core=tiny_core()
            core.vsa_encoder=CompositionalVSABPEEncoder(str(p/"vocab.json"),str(p/"merges.txt"),n_base=3)
            core._vec64_cache={}
            core.spiking_language_loop.ensure_tokens([0,1,2])
            r=n.capture_receiver(core,a.HarmonicGeometry.fixed(),owner_id="small-flat",
                                 module_to_zone=(0,1)*4)
            cue=core.vsa_encoder.project_token_to_cortex(1).float()
            # Controlled plane candidate solely for adapter/rollback testing;
            # not evidence that HMT-2 has learned a native role law.
            pair=np.array([.001,-.002])
            d=r.maps[0,0]@pair
            q=h.PlaneAction(r.identity,r.owner,"fixture-probe",core.chemistry.tick,0,0,0,pair,d,1.)
            anchor=capture_native_checkpoint(core)
            probe=n.run_probe(core,r,q,cue,disposable=True)
            after=capture_native_checkpoint(core)
            self.assertEqual(anchor,after)
            self.assertEqual(probe.origin,"native")
            self.assertEqual(probe.base.vocabulary,(0,1,2))
            self.assertTrue(probe.base.frames)
            self.assertEqual(probe.base.frames[0].tick,anchor.tick+1)
            response=h.assess_probe(r,q,probe,target=1)
            self.assertNotIn(response.status,("unmatched_clock_or_rollback","sham_mismatch",
                                              "unrealized_intervention"))
            # Qualification is NOT required; random untrained organism may
            # remain silent or respond discontinuously.
            self.assertTrue(np.isfinite(probe.base.scores).all())


if __name__=="__main__":
    unittest.main()
