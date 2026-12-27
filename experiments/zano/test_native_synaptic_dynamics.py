"""Wave44 native Torch comparisons; independent oracle for recorded rewiring."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from dual_time import Epoch
from native_dual_time import HeldInput,replay,_seal
from native_synaptic_dynamics import synaptic_replay,ContactMove,WiringEvent,_Engine
from test_native_factorized_dynamics import assert_frames,assert_owner
from test_native_event_dynamics import local_fixture,sparse_fixture
from synaptic_kernel import kernel,KernelUnavailable
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def positive_fixture():
    owner,s=local_fixture(seed=443)
    for t in vars(owner).values():
        if type(t) is torch.Tensor and t.dtype==torch.float32:
            t[t==0.]=0.
    for h in s:
        for t in (h.spikes,h.zone_weights,h.zone_state):
            t[t==0.]=0.
    return owner,s


@torch.no_grad()
def wired_native(owner,inputs,events,capture=False,capture_ticks=None):
    """Independent original native integrator with identical recorded moves."""
    state,inputs=_seal(owner,inputs)
    moves={e.tick:e.moves for e in events}
    frames=[]
    for h in inputs:
        for m in moves.get(h.epoch.start,()):
            state.recurrent_targets[m.source,m.slot]=m.target
        for t in range(h.epoch.start,h.epoch.end):
            plastic=capture and (capture_ticks is None or t in capture_ticks)
            out=state.integrate(h.spikes,h.zone_weights,h.snapshot(t),t,capture_eligibility=plastic)
            if capture:
                frames.append(replace(out,telemetry=dict(out.telemetry)))
    return SimpleNamespace(owner=state,frames=frames)


class SynapticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)
        try: kernel()
        except KernelUnavailable as exc:
            torch.set_num_threads(cls.threads)
            raise unittest.SkipTest(str(exc)) from exc

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_compiled_ablations_exact_native_every_frame(self):
        o,s=positive_fixture()
        untouched,_=positive_fixture()
        full=replay(o,s,capture=True)
        for indexed in (False,True):
            for fused in (False,True):
                out=synaptic_replay(o,s,indexed=indexed,fused=fused,verification_interval=7,
                                    capture=True,require_compiled=True)
                assert_frames(self,full,out)
                c=out.counters
                self.assertEqual(c["fused_ticks"],len(full.frames) if fused else 0)
                self.assertEqual(c["native_shadow_ticks"],(len(full.frames)+6)//7)
                self.assertIsNone(out.fallback_reason)
        assert_owner(self,o,untouched)

    def test_sparse_reverse_incidence_and_fused_projection_counts(self):
        o,s=sparse_fixture()
        full=replay(o,s,capture=True)
        a=synaptic_replay(o,s,indexed=True,fused=True,require_compiled=True,capture=True)
        b=synaptic_replay(o,s,indexed=False,fused=True,require_compiled=True,capture=True)
        assert_frames(self,full,a);assert_frames(self,full,b)
        self.assertGreater(a.counters["recurrent_partial_ticks"],0)
        self.assertLess(a.counters["recurrent_contacts"],b.counters["recurrent_contacts"])
        self.assertEqual(b.counters["routing_contact_visits"],0)

    def test_signed_zero_uses_native_torch_event_fallback(self):
        o,s=local_fixture()
        a=synaptic_replay(o,s,capture=True)
        assert_frames(self,replay(o,s,capture=True),a)
        self.assertEqual(a.fallback_reason,"negative_sign_bit")
        self.assertEqual(a.counters["fused_ticks"],0)
        with self.assertRaisesRegex(RuntimeError,"negative_sign_bit"):
            synaptic_replay(o,s,require_compiled=True)

    def test_subnormal_tie_and_clamp_positive_scalar_vector_tails(self):
        tiny=torch.finfo(torch.float32).tiny/4
        for n in (7,17,65):
            o=CorticalSynapticMesh(2,n,seed=449,connections_per_source=2)
            dest=torch.arange(n,dtype=torch.long).view(n,1).expand(n,2)
            o.zone_targets=dest.unsqueeze(0).expand(2,n,2).clone()
            o.recurrent_targets=dest.clone()
            o.zone_connection_weights.fill_(.5);o.recurrent_connection_weights.fill_(.5)
            v=torch.tensor([0.,tiny,.1,1.,2.,.7,1.9]).repeat((n+6)//7)[:n].clone()
            o.population_state=v.view(1,n).clone()
            o.eligibility.fill_(7.99);o.recurrent_eligibility.fill_(7.99)
            sp=v.view(1,1,n).expand(2,1,n).clone()
            s=[HeldInput(Epoch(0,23),sp,torch.ones(2),torch.tensor([[1.,0.,0.],[1.,0.,0.]]),2.,1.5)]
            assert_frames(self,replay(o,s,capture=True),
                          synaptic_replay(o,s,require_compiled=True,capture=True,verification_interval=1))

    def test_recorded_wiring_moves_local_index_and_native_oracle(self):
        o,s=sparse_fixture()
        untouched,_=sparse_fixture()
        ev=(WiringEvent(1,(ContactMove(3,0,9),ContactMove(3,1,9))),
            WiringEvent(3,(ContactMove(3,0,2),ContactMove(9,0,2))),
            WiringEvent(8,(ContactMove(3,0,3),ContactMove(3,1,3))),
            WiringEvent(9,(ContactMove(3,1,3),)))  # no-op
        full=wired_native(o,s,ev,True)
        a=synaptic_replay(o,s,wiring_events=ev,require_compiled=True,capture=True,verification_interval=1)
        b=synaptic_replay(o,s,wiring_events=ev,require_compiled=True,capture=True,indexed=False)
        assert_frames(self,full,a);assert_frames(self,full,b)
        self.assertEqual(a.counters["index_moves"],6)
        self.assertEqual(a.counters["wiring_moves"],6)
        self.assertEqual(b.counters["index_moves"],0)
        for e in ev[:3]:
            r=a.epoch_receipts[e.tick]
            self.assertGreaterEqual(r["recurrent_full_ticks"],2) # rebuild + actual independent shadow
        assert_owner(self,o,untouched)

    def test_wiring_validation_is_closed_and_before_mutation(self):
        o,s=sparse_fixture()
        untouched,_=sparse_fixture()
        for bad in ([WiringEvent(0,(ContactMove(0,0,1),))],
                    (WiringEvent(41,(ContactMove(0,0,1),)),),
                    (WiringEvent(1,(ContactMove(0,0,64),)),),
                    (WiringEvent(1,(ContactMove(0,0,1),ContactMove(0,0,2))),),
                    (WiringEvent(3,(ContactMove(0,0,1),)),WiringEvent(2,(ContactMove(0,0,1),)))):
            with self.assertRaises(ValueError):synaptic_replay(o,s,wiring_events=bad)
        assert_owner(self,o,untouched)

    def test_cache_cap_native_fallback_and_recorded_wiring(self):
        o,s=sparse_fixture()
        ev=(WiringEvent(2,(ContactMove(3,0,9),)),)
        with patch("native_synaptic_dynamics.MAX_SYNAPTIC_CACHE_BYTES",0):
            a=synaptic_replay(o,s,wiring_events=ev,capture=True)
        assert_frames(self,wired_native(o,s,ev,True),a)
        self.assertEqual(a.cache_peak_bytes,0)
        self.assertEqual(a.counters["native_ticks"],len(s))
        self.assertEqual(a.fallback_reason,"cache_cap")

    def test_selective_capture_and_abort_on_real_native_mismatch(self):
        o,s=positive_fixture()
        untouched,_=positive_fixture()
        mask=frozenset((0,3,7,9))
        a=synaptic_replay(o,s,capture=True,capture_ticks=mask,require_compiled=True)
        assert_frames(self,replay(o,s,capture=True,capture_ticks=mask),a)
        before=a.frames[1].winner_zone.clone()
        a.frames[0].winner_zone.fill_(99)
        self.assertTrue(torch.equal(before,a.frames[1].winner_zone))
        original=_Engine.step
        def corrupt(engine,state,*args,**kwargs):
            result=original(engine,state,*args,**kwargs)
            state.eligibility[0,0,0]=7.9375
            return result
        with patch("native_synaptic_dynamics._Engine.step",corrupt):
            with self.assertRaisesRegex(RuntimeError,"native owner mismatch"):
                synaptic_replay(o,s,require_compiled=True)
        assert_owner(self,o,untouched)

    def test_compiler_and_source_guards(self):
        o,s=positive_fixture()
        with patch("native_synaptic_dynamics.kernel",side_effect=KernelUnavailable("test FP guard")):
            a=synaptic_replay(o,s,capture=True)
        assert_frames(self,replay(o,s,capture=True),a)
        self.assertEqual(a.fallback_reason,"test FP guard")
        with patch("synaptic_kernel.SOURCE_SHA256","invalid"):
            with self.assertRaisesRegex(RuntimeError,"C source not qualified"):
                synaptic_replay(o,s)
        with self.assertRaises(ValueError):synaptic_replay(o,s,verification_interval=0)
        with self.assertRaises(ValueError):synaptic_replay(o,s,indexed=1)


if __name__=="__main__":
    unittest.main()
