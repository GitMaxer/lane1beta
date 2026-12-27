"""Wave43 native field/trace parity, dirty routing and fail-closed tests."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from dual_time import Epoch
from native_dual_time import HeldInput, replay
from native_event_dynamics import event_replay, _RecurrentCache, _counts
from native_factorized_dynamics import factorized_replay
from test_native_factorized_dynamics import assert_frames, assert_owner, equal
from ziwago.cortex.moe_cortex import CorticalSynapticMesh


def local_fixture(seed=843):
    z,n,k=4,32,3
    g=torch.Generator().manual_seed(seed)
    o=CorticalSynapticMesh(z,n,seed=seed,connections_per_source=k)
    # Duplicate ordered contacts and nonuniform weights; signed zero and
    # subnormal events must invalidate by bits rather than float equality.
    o.zone_targets[:,:,1]=o.zone_targets[:,:,0]
    o.recurrent_targets[:,1]=o.recurrent_targets[:,0]
    o.population_state.copy_(torch.rand((1,n),generator=g)*2)
    o.zone_connection_weights.copy_(torch.rand((z,n,k),generator=g))
    o.recurrent_connection_weights.copy_(torch.rand((n,k),generator=g))
    o.zone_connection_weights[0,0,1]=-0.
    o.recurrent_connection_weights[0,1]=-0.
    o.eligibility.fill_(-0.)
    o.recurrent_eligibility.fill_(.7)
    sp=torch.rand((z,1,n),generator=g)
    sp[0,0,0]=0.
    w=torch.tensor([.1,.2,.3,.4])
    chem=torch.tensor([[1.,0.,.1],[.7,.1,.2],[.4,.2,.3],[.2,.3,.4]])
    tiny=torch.finfo(torch.float32).tiny/4
    ach,release=1.,1.
    schedule=[]
    start=0
    for i in range(24):
        sp,w,chem=sp.clone(),w.clone(),chem.clone()
        mode=i%8
        if mode==1:sp[0,0,0]=-0. if i==1 else tiny
        elif mode==2:chem[1,0]=.1 if i==2 else .8
        elif mode==3:w[2]=.95 if i==3 else .05
        elif mode==4:ach=2. if i==4 else .1
        elif mode==5:chem[:,2]=2. # unused load
        elif mode==6:release=0. if i==6 else 1.5
        elif mode==7:sp[3]=torch.rand((1,n),generator=g)
        ticks=(1,2,3,1,4,2,1,5)[mode]
        schedule.append(HeldInput(Epoch(start,start+ticks),sp,w,chem,ach,release))
        start+=ticks
    return o,schedule


def sparse_fixture():
    z,n,k=2,64,2
    o=CorticalSynapticMesh(z,n,seed=847,connections_per_source=k)
    dest=torch.arange(n,dtype=torch.long).view(n,1).expand(n,k)
    o.zone_targets=dest.unsqueeze(0).expand(z,n,k).clone()
    o.recurrent_targets=dest.clone()
    o.zone_connection_weights.fill_(.5)
    o.recurrent_connection_weights.fill_(.5)
    spikes=torch.full((z,1,n),.8)
    spikes[1].fill_(.1)
    w=torch.ones(z)
    chemistry=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    schedule=[]
    for i in range(40):
        v=spikes.clone()
        v[0,0,3]=.1+.8*(i%2)
        schedule.append(HeldInput(Epoch(i,i+1),v,w,chemistry,1.,1.))
    return o,schedule


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_ablations_and_adaptive_match_native_frames(self):
        o,s=local_fixture()
        untouched,_=local_fixture()
        full=replay(o,s,capture=True)
        for edge in (False,True):
            for rec in (False,True):
                for adaptive in (False,True):
                    out=event_replay(o,s,adaptive=adaptive,edge_tables=edge,
                                     recurrent_cache=rec,verification_interval=7,capture=True)
                    assert_frames(self,full,out)
                    c=out.counters
                    self.assertEqual(c["event_ticks"]+c["native_ticks"],len(full.frames))
                    self.assertEqual(c["native_shadow_ticks"],(c["event_ticks"]+6)//7)
                    self.assertEqual(c["recurrent_full_ticks"]+c["recurrent_partial_ticks"]+
                                     c["recurrent_reused_ticks"],len(full.frames)+c["native_shadow_ticks"])
        assert_owner(self,o,untouched)

    def test_zone_invalidation_separates_spikes_chemistry_weights_ach_and_load(self):
        o,s=local_fixture()
        # One shadow on initial tick only: inspect work after cold preparation.
        out=event_replay(o,s,verification_interval=128)
        r=out.epoch_receipts
        self.assertEqual((r[0]["projected_rows"],r[0]["chemical_rows"]), (8,8))
        self.assertEqual((r[1]["projected_rows"],r[1]["qualified_rows"],r[1]["edge_table_rows"]),(1,1,2))
        self.assertEqual((r[2]["projected_rows"],r[2]["chemical_rows"],r[2]["qualified_rows"]),(0,1,1))
        self.assertEqual((r[3]["projected_rows"],r[3]["chemical_rows"],r[3]["qualified_rows"]),(0,0,1))
        for i in (4,5):
            self.assertEqual((r[i]["projected_rows"],r[i]["chemical_rows"],r[i]["qualified_rows"],r[i]["winner_reductions"]),(0,0,0,0))
        self.assertEqual((r[6]["projected_rows"],r[6]["qualified_rows"]),(0,4))
        self.assertEqual((r[7]["projected_rows"],r[7]["qualified_rows"]),(1,1))
        assert_owner(self,replay(o,s).owner,out.owner)

    def test_sparse_recurrent_end_to_end_and_actual_shadow(self):
        o,s=sparse_fixture()
        full=replay(o,s,capture=True)
        out=event_replay(o,s,verification_interval=8,capture=True)
        assert_frames(self,full,out)
        self.assertGreater(out.counters["recurrent_partial_ticks"],0)
        self.assertGreater(out.counters["native_shadow_ticks"],1)
        self.assertLess(out.counters["recurrent_contacts"],
                        (len(full.frames)+out.counters["native_shadow_ticks"])*o.n_population*o.connections_per_source)
        self.assertLess(out.counters["projected_rows"],len(full.frames)*o.n_zones)

    def test_ordered_dirty_contact_rebuild_duplicate_cancellation_rounding(self):
        n,k=64,4
        o=CorticalSynapticMesh(2,n,seed=857,connections_per_source=k)
        o.recurrent_targets=torch.arange(n,dtype=torch.long).view(n,1).expand(n,k).clone()
        # Many inputs to target 0 in original order; dirty rebuilding must
        # replay unchanged contributors, not subtract old rounded totals.
        o.recurrent_targets[:8,0]=0
        o.recurrent_connection_weights.fill_(.1234567)
        o.recurrent_connection_weights[0,1]=-0.
        state=o.population_state.clone()
        state.fill_(1.)
        cache=_RecurrentCache(o)
        c=_counts()
        for i in range(35):
            state=state.clone()
            state[0,1]=[0.,-0.,torch.finfo(torch.float32).tiny/4,1.123456,1.,.04,1.][i%7]
            o.population_state=state
            ref=torch.zeros_like(state)
            events=state.unsqueeze(-1)*o.recurrent_connection_weights.unsqueeze(0)
            ref.scatter_add_(1,o.recurrent_targets.reshape(1,-1),events.reshape(1,-1))
            self.assertTrue(equal(ref,cache.project(o,c)),i)
        self.assertGreater(c["recurrent_partial_ticks"],0)
        self.assertEqual(c["recurrent_full_ticks"],1)
        self.assertTrue(equal(cache.project(o,c),ref))
        self.assertGreater(c["recurrent_reused_ticks"],0)

    def test_adaptive_observation_and_native_fallback_keep_cache_correct(self):
        o,s=local_fixture()
        # Force alternating measured choices with a private test-only
        # policy, including many native ticks between recomputations.
        actions=iter(["event","native"]*12)
        with patch("native_event_dynamics.EventCostPolicy.choose",
                   side_effect=lambda *a: (None,next(actions),"test")):
            out=event_replay(o,s,adaptive=True,capture=True)
        assert_frames(self,replay(o,s,capture=True),out)
        self.assertGreater(out.counters["native_ticks"],0)
        self.assertGreater(out.counters["event_ticks"],0)

    def test_cap_uses_native_no_cache(self):
        o,s=local_fixture()
        with patch("native_event_dynamics.MAX_EVENT_CACHE_BYTES",0):
            out=event_replay(o,s,adaptive=True,capture=True)
        assert_frames(self,replay(o,s,capture=True),out)
        self.assertEqual(out.counters["event_ticks"],0)
        self.assertEqual(out.cache_peak_bytes,0)
        self.assertTrue(all(r["reason"]=="cache_cap" for r in out.epoch_receipts))

    def test_selective_capture_does_not_alias_or_change_owner(self):
        o,s=local_fixture()
        mask=frozenset((0,3,7,9))
        out=event_replay(o,s,verification_interval=2,capture=True,capture_ticks=mask)
        assert_frames(self,replay(o,s,capture=True,capture_ticks=mask),out)
        before=out.frames[1].winner_zone.clone()
        out.frames[0].winner_zone.fill_(99)
        self.assertTrue(torch.equal(before,out.frames[1].winner_zone))
        assert_owner(self,out.owner,event_replay(o,s).owner)

    def test_corrupted_event_fails_native_verification_and_owner_untouched(self):
        o,s=local_fixture()
        untouched,_=local_fixture()
        from native_event_dynamics import _step
        def corrupt(*a,**kw):
            frame=_step(*a,**kw)
            a[0].eligibility[0,0,0]=7.9375
            return frame
        with patch("native_event_dynamics._step",side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError,"native owner mismatch"):
                event_replay(o,s)
        assert_owner(self,o,untouched)

    def test_guard_invalid_flags_and_interval(self):
        o,s=local_fixture()
        for opts in (dict(verification_interval=0),dict(verification_interval=129),
                     dict(adaptive=1),dict(capture_ticks=frozenset({0})),
                     dict(capture=True,capture_ticks=frozenset({-1}))):
            with self.assertRaises(ValueError):
                event_replay(o,s,**opts)
        with patch("native_factorized_dynamics.NATIVE_SOURCE_SHA256","invalid"):
            with self.assertRaisesRegex(ValueError,"not qualified"):
                event_replay(o,s)
        with patch("native_factorized_dynamics.torch.get_num_threads",return_value=2):
            with self.assertRaisesRegex(ValueError,"single-thread"):
                event_replay(o,s)

    def test_wave42_unchanged_default_projection_and_masks(self):
        o,s=local_fixture()
        full=replay(o,s,capture=True)
        for edge in (False,True):
            assert_frames(self,full,factorized_replay(o,s,edge_cache=edge,capture=True))


if __name__=="__main__":
    unittest.main()
