"""Wave42: exact native oracle, boundaries, signed zeros and fail-closed guards."""
import unittest
from dataclasses import fields
from unittest.mock import patch
import torch

from tools.probes.zano_research_criticality_b0481df.held_mesh_replay import Epoch
from tools.probes.zano_research_criticality_b0481df.held_mesh_replay import HeldInput, replay
from tools.probes.zano_research_criticality_b0481df.native_factorized_dynamics import factorized_replay
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def equal(x, y):
    if x.dtype == torch.float32:
        return torch.equal(x.view(torch.int32), y.view(torch.int32))
    return torch.equal(x, y)


def assert_owner(test, a, b):
    test.assertEqual(set(vars(a)), set(vars(b)))
    for k, x in vars(a).items():
        y = getattr(b, k)
        if torch.is_tensor(x):
            test.assertTrue(equal(x, y), k)
        else:
            test.assertEqual(x, y, k)


def assert_frames(test, full, other):
    test.assertEqual(len(full.frames),len(other.frames))
    for a,b in zip(full.frames,other.frames):
        for f in fields(a):
            x,y=getattr(a,f.name),getattr(b,f.name)
            if torch.is_tensor(x):
                test.assertTrue(equal(x,y),(a.tick_id,f.name))
            else:
                test.assertEqual(x,y,(a.tick_id,f.name))
    assert_owner(test,full.owner,other.owner)


def fixture(seed=42):
    n=8
    gen=torch.Generator().manual_seed(seed)
    o=CorticalSynapticMesh(2,n,seed=seed,connections_per_source=2)
    o.population_state=torch.rand((1,n),generator=gen)*2
    o.eligibility.copy_(torch.rand(o.eligibility.shape,generator=gen)*8)
    o.recurrent_eligibility.copy_(torch.rand(o.recurrent_eligibility.shape,generator=gen)*8)
    o.zone_connection_weights.copy_(torch.rand(o.zone_connection_weights.shape,generator=gen))
    o.recurrent_connection_weights.copy_(torch.rand(o.recurrent_connection_weights.shape,generator=gen)*.5)
    schedule=[]
    start=0
    for i,ticks in enumerate((1,2,17,32,8)):
        spikes=torch.rand((2,1,n),generator=gen)*1.5
        if i%2:spikes[1].zero_()
        chemistry=torch.tensor([[.95,.05,0.],[.35,.2,2.]]) if i%2 else torch.tensor([[.3,.25,1.],[1.,0.,0.]])
        schedule.append(HeldInput(Epoch(start,start+ticks),spikes,torch.tensor([.7,.3]),chemistry,
                                  .5 if i%2 else 2.,1.5 if i%2 else .3))
        start+=ticks
    return o,schedule


def identity_fixture(*,zero=False,ticks=64):
    n=8
    o=CorticalSynapticMesh(2,n,seed=43,connections_per_source=1)
    o.zone_targets=torch.arange(n,dtype=torch.long).view(1,n,1).expand(2,n,1).clone()
    o.recurrent_targets=torch.arange(n,dtype=torch.long).view(n,1).clone()
    o.population_state.fill_(0. if zero else 1.5)
    o.eligibility.fill_(2.)
    o.recurrent_eligibility.fill_(3.)
    spikes=torch.zeros(2,1,n)
    if not zero:spikes[0].fill_(1.)
    h=HeldInput(Epoch(0,ticks),spikes,torch.tensor([1.,0.]),torch.tensor([[1.,0.,0.],[1.,0.,0.]]),2.,.1)
    return o,[h]


class FactorizedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_dynamic_ticks_across_chemistry_and_short_epochs(self):
        o,s=fixture()
        untouched,_=fixture()
        full=replay(o,s,capture=True)
        for edge in (False,True):
            for fixed in (False,True):
                other=factorized_replay(o,s,fixed_witness=fixed,edge_cache=edge,capture=True)
                assert_frames(self,full,other)
                self.assertTrue(all(r["native_calls"]>=1 for r in other.epoch_receipts))
                self.assertEqual(other.native_calls+other.factorized_calls+other.trace_only_ticks,len(full.frames))
                self.assertLessEqual(other.prepared_fields,len(s))
                self.assertEqual(other.epoch_receipts[0]["prepared_fields"],0)
                self.assertEqual(other.prepared_edge_tables,2*other.prepared_fields if edge else 0)
                if not fixed:
                    self.assertEqual(other.native_calls,len(s))
                    self.assertEqual(other.trace_only_ticks,0)
                    self.assertEqual(other.prepared_fields,len(s)-1)
                    self.assertGreater(other.cache_peak_bytes,0)
        assert_owner(self,o,untouched)

    def test_independent_native_witness_after_factorized_candidate(self):
        o,s=identity_fixture()
        full=replay(o,s,capture=True)
        always=replay(o,s,enabled=True,capture=True)
        other=factorized_replay(o,s,fixed_witness=True,capture=True)
        assert_frames(self,full,other)
        self.assertEqual(other.verification_ticks,1)
        self.assertEqual(other.native_calls,2)
        self.assertGreater(other.factorized_calls,0)
        self.assertGreater(other.trace_only_ticks,0)
        self.assertEqual(other.epoch_receipts[0]["admitted_at"],
                         always.epoch_receipts[0]["admitted_at"]+1)
        self.assertEqual(o.total_steps,0)

    def test_zero_boundary_has_no_new_cache(self):
        o,s=identity_fixture(zero=True)
        full=replay(o,s,capture=True)
        other=factorized_replay(o,s,fixed_witness=True,capture=True)
        assert_frames(self,full,other)
        self.assertEqual((other.native_calls,other.prepared_fields,other.factorized_calls),(1,0,0))
        self.assertEqual(other.trace_only_ticks,63)
        self.assertEqual(other.cache_peak_bytes,0)

    def test_duplicate_targets_ties_signed_zero_and_subnormal(self):
        o,s=identity_fixture(ticks=18)
        n=o.n_population
        # Both zones offer the same signed-zero/subnormal/dense vector;
        # duplicate contacts are native-valid and test scatter order.
        o=CorticalSynapticMesh(2,n,seed=47,connections_per_source=2)
        dest=torch.arange(n,dtype=torch.long).view(n,1).expand(n,2).clone()
        o.zone_targets=dest.unsqueeze(0).expand(2,n,2).clone()
        o.recurrent_targets=dest.clone()
        tiny=torch.finfo(torch.float32).tiny/4
        v=torch.tensor([-0.,tiny,0.,.2,.7,1.,1.5,2.])
        o.population_state=v.view(1,n).clone()
        o.zone_connection_weights[...,0]=.5
        o.zone_connection_weights[...,1]=.5
        o.zone_connection_weights[:,0,1]=-0.
        o.recurrent_connection_weights[0,1]=-0.
        o.eligibility.fill_(-0.)
        o.recurrent_eligibility.fill_(-0.)
        spikes=v.view(1,1,n).expand(2,1,n).clone()
        s=[HeldInput(Epoch(0,18),spikes,torch.ones(2),torch.tensor([[1.,0.,0.],[1.,0.,0.]]),2.,1.)]
        full=replay(o,s,capture=True)
        for edge in (False,True):
            for fixed in (False,True):
                assert_frames(self,full,factorized_replay(o,s,fixed_witness=fixed,edge_cache=edge,capture=True))
        self.assertEqual(int(full.frames[0].winner_zone[0,4]),0)

    def test_edge_cache_cap_fallback(self):
        o,s=fixture()
        full=replay(o,s,capture=True)
        with patch("tools.probes.zano_research_criticality_b0481df.native_factorized_dynamics.MAX_EDGE_CACHE_BYTES",0):
            other=factorized_replay(o,s,edge_cache=True,capture=True)
        assert_frames(self,full,other)
        self.assertEqual(other.prepared_edge_tables,0)
        self.assertTrue(all(r["edge_cache_fallback"] for r in other.epoch_receipts if r["prepared_fields"]))

    def test_selective_capture_and_independent_storage(self):
        o,s=identity_fixture()
        mask=frozenset((0,2,33,63))
        full=replay(o,s,capture=True,capture_ticks=mask)
        other=factorized_replay(o,s,fixed_witness=True,capture=True,capture_ticks=mask)
        assert_frames(self,full,other)
        for f in fields(other.frames[0]):
            ts=[getattr(frame,f.name) for frame in other.frames]
            ts=[t for t in ts if torch.is_tensor(t)]
            self.assertEqual(len({t.untyped_storage().data_ptr() for t in ts}),len(ts),f.name)
        for f in other.frames:
            self.assertEqual(f.zonal_eligibility is not None,f.tick_id in mask)
            self.assertEqual(f.recurrent_eligibility is not None,f.tick_id in mask)
        before=other.frames[1].winner_zone.clone()
        other.frames[0].winner_zone.fill_(99)
        self.assertTrue(torch.equal(before,other.frames[1].winner_zone))

    def test_failed_native_verification_aborts_without_partial_owner(self):
        o,s=identity_fixture()
        untouched,_=identity_fixture()
        def false_fixed(state,held,field,tick,capture,plastic):
            # Disposable experiment fault: lie by leaving activity unchanged.
            state.last_tick_id=tick
            state.total_steps+=1
            return None
        with patch("tools.probes.zano_research_criticality_b0481df.native_factorized_dynamics._step",side_effect=false_fixed):
            with self.assertRaisesRegex(RuntimeError,"failed native verification"):
                factorized_replay(o,s,fixed_witness=True)
        assert_owner(self,o,untouched)

    def test_source_pin_and_input_contract_fail_closed(self):
        o,s=fixture()
        untouched,_=fixture()
        with patch("tools.probes.zano_research_criticality_b0481df.native_factorized_dynamics.NATIVE_SOURCE_SHA256","0"*64):
            with self.assertRaisesRegex(ValueError,"source not qualified"):
                factorized_replay(o,s)
        for kw in (dict(fixed_witness=1),dict(edge_cache=1),dict(capture_ticks=frozenset((0,))),
                   dict(capture=True,capture_ticks=frozenset((False,))),
                   dict(capture=True,capture_ticks=frozenset((500,)))):
            with self.assertRaises(ValueError):
                factorized_replay(o,s,**kw)
        assert_owner(self,o,untouched)

    def test_logical_negative_view_rejected_before_clone(self):
        from dataclasses import replace
        o,s=fixture()
        untouched,_=fixture()
        negative=torch._neg_view(-s[0].spikes.clone())
        self.assertTrue(negative.is_neg())
        self.assertTrue(torch.equal(negative,s[0].spikes))
        with self.assertRaisesRegex(ValueError,"unsupported tensor"):
            factorized_replay(o,[replace(s[0],spikes=negative),*s[1:]])
        assert_owner(self,o,untouched)

    def test_schedule_callback_is_not_invoked(self):
        o,s=fixture()
        untouched,_=fixture()
        invoked=[]
        def delayed():
            invoked.append(True)
            yield from s
        with self.assertRaisesRegex(ValueError,"explicit held input schedule"):
            factorized_replay(o,delayed())
        self.assertEqual(invoked,[])
        assert_owner(self,o,untouched)

    def test_endpoint_only_and_multithread_guard(self):
        o,s=fixture()
        full=replay(o,s)
        other=factorized_replay(o,s)
        self.assertEqual(other.frames,[])
        assert_owner(self,full.owner,other.owner)
        torch.set_num_threads(2)
        try:
            with self.assertRaisesRegex(ValueError,"single-thread CPU"):
                factorized_replay(o,s)
        finally:
            torch.set_num_threads(1)


if __name__=="__main__":
    unittest.main()
