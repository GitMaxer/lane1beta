"""RFC-07 prequential learning and local witnessed repair invariants."""
from dataclasses import replace
from types import MappingProxyType
import unittest
import numpy as np

from affordance_audit import make_world,dataset
from planning_audit import learn
from plasticity_audit import observed_trial, shifted_world, verify_query
from predictive_affordance import AffordanceBank,AffordancePlanner
from continual_affordance import ContinualAffordance
from adaptive_hierarchy import AdaptiveHierarchy,AdaptiveConfirmedPlanner
from hierarchical_geometry import Regions,PortalOverlay,confirmed_dijkstra
from recurrent_planning import EvidenceLedger,EdgeReceipt,GeometricCatalog,SearchBudget
from transport_audit import orbit,group
from connectome import RelationalFiberConnectome


class PlasticityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.u,cls.f,cls.b=learn(17)
        parts=[dataset(17,100+100*i,n,"rfc07:unit:"+str(i),cls.m,cls.u,cls.f,cls.b)[0]
               for i,n in enumerate((12,6,6))]
        cls.seed=AffordanceBank.fit(cls.b,*parts,min_bin=8,min_worlds=2)
    def setUp(self):
        self.p=ContinualAffordance(self.b,self.seed,fit_worlds=4,select_worlds=2,calibrate_worlds=2,
                                   fit_every=4,tournament_worlds=2,max_world_rows=48,max_fit_samples=384)
    def world(self,n,phase="original"):
        c,h,cue,_=shifted_world(17,23000+n,self.m,self.u,self.f,self.b,phase)
        return c,h,cue,EvidenceLedger(c)
    def step(self,n,phase="original"):
        c,h,cue,l=self.world(n,phase)
        s=self.p.begin(c,l,cue);trials,_=observed_trial(c,h,l,c.world+":unit")
        return s,self.p.finish(l,trials),c,cue,l
    def test_prequential_ticket_and_snapshot(self):
        c,h,cue,l=self.world(0);snap=self.p.begin(c,l,cue)
        old=snap.predict(self.b,"A",c.anchors[0],cue)
        with self.assertRaises(ValueError):self.p.begin(c,l,cue)
        trials,_=observed_trial(c,h,l,c.world+":unit")
        out=self.p.finish(l,trials)
        self.assertEqual(out.revision,1);self.assertEqual(out.used,snap.expert)
        self.assertEqual(old,snap.predict(self.b,"A",c.anchors[0],cue))
        self.assertEqual(snap.revision,0)
        with self.assertRaises(TypeError):snap.priors["A","available"]=0
    def test_fresh_world_required(self):
        _,_,c,cue,l=self.step(1)
        with self.assertRaises(ValueError):self.p.begin(c,EvidenceLedger(c),cue)
        with self.assertRaises(ValueError):self.p.finish(l,[])
    def test_preobserved_world_rejected(self):
        c,h,cue,l=self.world(2);observed_trial(c,h,l,c.world+":unit")
        with self.assertRaises(ValueError):self.p.begin(c,l,cue)
    def test_world_ticket_ledger_identity(self):
        c,h,cue,l=self.world(3);self.p.begin(c,l,cue)
        wrong=EvidenceLedger(c);trials,_=observed_trial(c,h,wrong,c.world+":other")
        with self.assertRaises(ValueError):self.p.finish(wrong,trials)
        self.p.cancel()
    def test_cancel_spends_world_and_events(self):
        c,h,cue,l=self.world(4);self.p.begin(c,l,cue)
        observed_trial(c,h,l,c.world+":unit");self.p.cancel()
        self.assertTrue(l.used_events<=self.p.seen)
        with self.assertRaises(ValueError):self.p.begin(c,EvidenceLedger(c),cue)
    def test_replay_even_unused_receipt(self):
        _,_,_,_,l0=self.step(5)
        c,h,cue,l=self.world(6);self.p.begin(c,l,cue)
        trials,_=observed_trial(c,h,l,c.world+":unit")
        l.start(next(iter(l0.used_events)))
        with self.assertRaises(ValueError):self.p.finish(l,trials)
    def test_duplicate_trial_rejected_without_state_change(self):
        c,h,cue,l=self.world(7);self.p.begin(c,l,cue)
        trials,_=observed_trial(c,h,l,c.world+":unit")
        with self.assertRaises(ValueError):self.p.finish(l,trials+[trials[0]])
        self.assertEqual(self.p.revision,0)
        self.p.finish(l,trials)
    def test_unrecorded_receipt_rejected(self):
        c,h,cue,l=self.world(8);self.p.begin(c,l,cue)
        trials,_=observed_trial(c,h,l,c.world+":unit")
        e,tr=trials[0]
        with self.assertRaises(ValueError):self.p.finish(l,[(replace(e,event_id="unrecorded"),tr)])
    def test_independent_candidate_waits_future_worlds(self):
        self.p.train_when_stable=True
        for i in range(8):self.step(100+i)
        other=set(self.p.experts)-{self.p.seed}
        self.assertTrue(other)
        for k in other:self.assertEqual(len(self.p.scores[k]),0)
        self.assertNotIn(self.p.active,other)
        self.step(108)
        for k in other:self.assertLessEqual(len(self.p.scores[k]),1)
        self.assertNotIn(self.p.active,other)
    def test_drift_then_memory_recall(self):
        for i in range(4):self.step(200+i)
        for i in range(4):self.step(210+i,"reversed")
        self.assertIsNone(self.p.active)
        for i in range(4):self.step(220+i)
        self.assertIsNotNone(self.p.active)
    def test_bounded_training_window_and_expert_count(self):
        for i in range(16):self.step(300+i,"reversed")
        self.assertEqual(len(self.p.window),8)
        self.assertLessEqual(len(self.p.experts),self.p.max_experts)
        self.assertIn(self.p.seed,self.p.experts)
        self.assertGreater(self.p.fit_calls,0)
    def test_stable_worlds_do_not_trigger_refit(self):
        for i in range(12):self.step(400+i)
        self.assertEqual(self.p.fit_calls,0)
    def test_shared_feature_budget_independent_of_expert_count(self):
        self.p.train_when_stable=True
        for i in range(8):self.step(500+i)
        self.assertGreater(len(self.p.experts),1)
        old=self.p.feature_calls;old_scores=self.p.prediction_calls
        c,h,cue,l=self.world(509);self.p.begin(c,l,cue)
        self.assertEqual(self.p.feature_calls-old,len(c.proposals))
        self.assertEqual(self.p.prediction_calls-old_scores,len(c.proposals)*len(self.p.experts))
        self.p.cancel()
    def test_sparse_feedback_ages_experts_and_abstains(self):
        for i in range(2):
            c,h,cue,l=self.world(600+i);self.p.begin(c,l,cue)
            trials,_=observed_trial(c,h,l,c.world+":unit")
            self.p.finish(l,trials[:1])
        self.assertIsNone(self.p.active)
        self.assertTrue(all(x is None for x in self.p.scores[self.p.seed]))
    def test_canceled_world_ages_gate(self):
        for i in range(2):
            c,h,cue,l=self.world(610+i);self.p.begin(c,l,cue);self.p.cancel()
        self.assertIsNone(self.p.active)
        self.assertEqual(self.p.revision,2)
    def test_prediction_budget_and_expired_scope(self):
        c,h,cue,l=self.world(9)
        self.p.max_predictions=1
        with self.assertRaises(ValueError):self.p.begin(c,l,cue)
        self.assertIsNone(self.p._pending)
        with self.assertRaises(ValueError):self.p.snapshot.predict(type("B",(),{"snapshot":"unknown"})(),"A",c.anchors[0],cue)
    def test_planner_prediction_does_not_create_receipt(self):
        c,h,cue,l=self.world(10);snap=self.p.begin(c,l,cue)
        planner=AffordancePlanner(c,snap,cue)
        planner.search(l,c.ids[0],c.ids[-1],alternatives=1)
        self.assertEqual(l.version,0)


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m,u,f,b=learn(41);idx,_=orbit(1741,u,group(),"p7:test")
        cls.c=GeometricCatalog.build(idx,b,f,world="rfc07:unit:hier",epoch="0")
        cls.regions=Regions.discover(cls.c,radius=.65,max_regions=16)
    def setUp(self):
        self.l=EvidenceLedger(self.c);self.seq=0
    def rec(self,a,r,d=None,blocked=False):
        self.seq+=1
        e=EdgeReceipt(self.c.scope,f"rfc07:unit:e:{self.seq}","unit_sensor",a,r,a if blocked else d,
                      "blocked" if blocked else "traversed")
        self.l.record(e);return e
    def partition(self,k=3):
        m={n:i%k for i,n in enumerate(self.c.ids)}
        return Regions(self.c.scope,MappingProxyType(m),tuple(self.c.ids[:k]),1.,2.,0)
    def pair(self,m,same=True):
        return next((a,b) for a in self.c.ids for b in self.c.ids if a!=b and (m[a]==m[b])==same)
    def populated(self):
        for k,p in self.c.proposals.items():self.rec(*k,p.target)
        return AdaptiveHierarchy(self.l,self.partition())
    def match(self,overlay):
        for a,b in zip(self.c.ids,self.c.ids[::-1]):verify_query(self.l,overlay,a,b)
    def test_empty_topology_and_first_boundary(self):
        h=AdaptiveHierarchy(self.l,self.partition());a,b=self.pair(h.members,False)
        self.assertEqual(h.query(self.l,a,b).status,"unknown")
        self.rec(a,"A",b)
        self.assertEqual(h.query(self.l,a,b).status,"stale")
        r=h.repair();self.assertEqual(r.dirty_regions,2)
        q=h.query(self.l,a,b);self.assertEqual(q.status,"evidence_path")
        self.assertEqual(set(h.snapshot.portals),{a,b})
    def test_local_repair_reuses_clean_pieces(self):
        h=AdaptiveHierarchy(self.l,self.partition());a,b=self.pair(h.members)
        old=dict(h.pieces);self.rec(a,"A",b);r=h.repair()
        self.assertEqual(r.dirty_regions,1)
        self.assertTrue(all(h.pieces[i] is p for i,p in old.items() if i!=h.members[a]))
    def test_agreeing_receipt_fast_path_preserves_support(self):
        a,b=self.pair(self.partition().members,False);initial=self.rec(a,"A",b)
        h=AdaptiveHierarchy(self.l,self.partition());old=h.snapshot;self.rec(a,"A",b)
        r=h.repair();self.assertEqual((r.expansions,r.scans,r.assembly_items,r.dirty_regions),(0,0,0,0))
        self.assertEqual(h.query(self.l,a,b).edges[0].event_ids,(initial.event_id,))
        self.assertFalse(old.valid(self.l))
    def test_blocked_without_observed_arc_needs_no_rebuild(self):
        h=AdaptiveHierarchy(self.l,self.partition());self.rec(self.c.ids[0],"A",blocked=True)
        r=h.repair();self.assertEqual(r.dirty_regions,0);self.assertTrue(h.valid(self.l))
    def test_conflict_removes_portal_and_route(self):
        a,b=self.pair(self.partition().members,False);self.rec(a,"A",b)
        h=AdaptiveHierarchy(self.l,self.partition());self.rec(a,"A",blocked=True)
        r=h.repair();self.assertEqual(r.dirty_regions,2)
        self.assertEqual(h.snapshot.portals,());self.assertEqual(h.query(self.l,a,b).status,"unknown")
        self.assertEqual(self.l.edge(a,"A").status,"conflict")
    def test_conflict_sticky_after_agree(self):
        a,b=self.pair(self.partition().members,False);self.rec(a,"A",b);self.rec(a,"A",blocked=True)
        h=AdaptiveHierarchy(self.l,self.partition());self.rec(a,"A",b);h.repair()
        self.assertEqual(h.query(self.l,a,b).status,"unknown")
    def test_batch_add_then_conflict_never_publishes_arc(self):
        h=AdaptiveHierarchy(self.l,self.partition());a,b=self.pair(h.members,False)
        self.rec(a,"A",b);self.rec(a,"A",blocked=True);h.repair()
        self.assertEqual(h.query(self.l,a,b).status,"unknown")
    def test_same_destination_parallel_actions_preserve_portal(self):
        a,b=self.pair(self.partition().members,False);self.rec(a,"A",b);self.rec(a,"B",b)
        h=AdaptiveHierarchy(self.l,self.partition());self.rec(a,"A",blocked=True);h.repair()
        self.assertEqual(set(h.snapshot.portals),{a,b})
        self.assertEqual(h.query(self.l,a,b).edges[0].relation,"B")
    def test_budget_failure_keeps_stale_snapshot_and_retries(self):
        h=self.populated();old=h.snapshot
        a=self.c.ids[0];self.rec(a,"A",blocked=True)
        r=h.repair(max_expansions=0)
        # Some pure boundary removal may require no local route work; force a
        # tiny macro/assembly limit for a deterministic failure if necessary.
        if r.status!="budget":
            h.limits=(200000,2000000,100000,1000000,8192,1000000,1)
            old=h.snapshot;self.rec(self.c.ids[1],"B",blocked=True);r=h.repair()
        self.assertEqual(r.status,"budget");self.assertIs(h.snapshot,old)
        self.assertFalse(h.valid(self.l))
        h.limits=(200000,2000000,100000,1000000,8192,1000000,2000000)
        self.assertEqual(h.repair().status,"published");self.match(h)
    def test_split_reclassifies_edges_exactly(self):
        for k,p in self.c.proposals.items():self.rec(*k,p.target)
        h=AdaptiveHierarchy(self.l,self.partition(1));before=self.c.anchor_digest
        r=h.adapt(split_size=8,min_active=4,merge_size=3,split_radius=.65,max_regions=32)
        self.assertEqual(r.status,"published");self.assertGreater(len(h.pieces),1)
        self.assertEqual(before,self.c.anchor_digest)
        self.match(h)
    def test_merge_small_connected_low_activity_regions(self):
        a,b=min(((a,b) for a in self.c.ids for b in self.c.ids if a!=b),key=lambda q:np.linalg.norm(self.c.anchor(q[0])-self.c.anchor(q[1])))
        self.rec(a,"A",b)
        h=AdaptiveHierarchy(self.l,self.partition(len(self.c.ids)))
        r=h.adapt(split_size=8,min_active=4,merge_size=3,merge_radius=2.)
        self.assertEqual(r.merges,1);self.assertEqual(h.members[a],h.members[b]);self.match(h)
    def test_no_geometry_budget_no_split(self):
        for k,p in self.c.proposals.items():self.rec(*k,p.target)
        h=AdaptiveHierarchy(self.l,self.partition(1));old=h.snapshot
        r=h.adapt(split_size=8,min_active=4,merge_size=3,max_geometry=1)
        self.assertEqual(r.status,"unchanged");self.assertIs(old,h.snapshot)
    def test_random_sparse_repair_matches_flat(self):
        rng=np.random.default_rng(42);h=AdaptiveHierarchy(self.l,self.partition())
        keys=list(self.c.proposals)
        for j in rng.permutation(len(keys))[:24]:
            k=keys[int(j)];self.rec(*k,self.c.proposals[k].target);h.repair();self.match(h)
    def test_exact_published_overlay_after_repair(self):
        h=self.populated()
        self.rec(self.c.ids[0],"A",blocked=True);h.repair()
        full=PortalOverlay.build(self.l,self.partition())
        for a,b in zip(self.c.ids,self.c.ids[::-1]):
            x=h.query(self.l,a,b);y=full.query(self.l,a,b)
            self.assertEqual(x.status,y.status);self.assertEqual(x.energy,y.energy)
    def test_foreign_ledger_rejected(self):
        h=self.populated();other=EvidenceLedger(self.c)
        self.assertFalse(h.valid(other));self.assertEqual(h.query(other,self.c.ids[0],self.c.ids[1]).status,"stale")
    def test_adapter_repairs_agreeing_receipt(self):
        h=self.populated();a=self.c.ids[0];b=self.c.proposals[a,"A"].target
        self.rec(a,"A",b)
        p=AdaptiveConfirmedPlanner(self.c,h)
        q=p.search(self.l,a,b,allow_unknown=False,alternatives=1)
        self.assertTrue(q.hypotheses);self.assertEqual((p.repairs,p.repair_expansions,p.fallbacks),(1,0,0))
    def test_adapter_maintenance_disabled_falls_back(self):
        h=self.populated();a=self.c.ids[0];b=self.c.proposals[a,"A"].target
        self.rec(a,"A",b)
        p=AdaptiveConfirmedPlanner(self.c,h,max_repairs=0)
        q=p.search(self.l,a,b,allow_unknown=False,alternatives=1)
        self.assertTrue(q.hypotheses);self.assertEqual((p.repairs,p.fallbacks),(0,1))


if __name__=="__main__":unittest.main()
