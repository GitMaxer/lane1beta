"""Incremental exact demand transitions, waiting events and monotone view guards."""
from dataclasses import replace
import os
import unittest

from .extraction import (ExtractionBudget,GraphRequest,extract_view,extend_view,verify_current_view)
from .path_extraction import PathSpec,extract_path_view
from .demand_engine import ProductDemand
from .test_extraction import FixtureMap,Role,Fact
from .test_path_extraction import plan
from .benchmark_extraction import load_core
from .benchmark_path_extraction import make_fixture,BASE,oracle_class,proof_class
from .proofs import Rule,reason


def head_seed(world,p,budget,owner="owner"):
    q=GraphRequest(owner,world.version,p.context,(p.head,),1,subjects=(p.subject,),
                   domain_dispatch=False)
    initial=extract_view(world,q,budget,owner=owner)
    return replace(initial,roles=p.roles,complete=False,reason="head_only_seed")


class DemandEngineTests(unittest.TestCase):
    def setUp(self):
        roles=tuple(Role(r,"N","N",False) for r in ("r","s","t","h"))+(Role("g","N","N"),)
        facts=(Fact("ab-r","ctx","a","r","b","1"),Fact("ab-t","ctx","a","t","b","2"),
               Fact("bc-s","ctx","b","s","c","3"),Fact("ag","ctx","a","g","c","4"))
        self.world=FixtureMap({x:"N" for x in "abc"},roles,facts)
        self.p=plan(self.world,(PathSpec("one",("r","s")),PathSpec("two",("t","s"))))
        self.b=ExtractionBudget(max_work_units=10000)
        self.view=head_seed(self.world,self.p,self.b)

    def test_waiting_slot_shared_across_different_prefixes_once(self):
        e=ProductDemand(self.p,emit_deltas=True)
        a=e.advance(self.view,10000)
        self.assertEqual(set(a.pending),{("a","r"),("a","t")})
        self.assertFalse(a.closed)
        self.assertEqual(len(e.drain_pending_deltas()),2)
        x=extend_view(self.world,self.view,a.pending,self.b,owner="owner")
        b=e.advance(x.view,10000,requested=a.pending)
        self.assertEqual(b.pending,(("b","s"),))
        self.assertEqual(e.pending_features(),((("b","s"),"body",2),))
        deltas=e.drain_pending_deltas()
        self.assertEqual([d.waiting_count for d in deltas if d.kind=="upsert"],[1,2])
        y=extend_view(self.world,x.view,b.pending,self.b,owner="owner")
        c=e.advance(y.view,10000,requested=b.pending)
        self.assertTrue(c.closed)
        self.assertEqual(c.pending,())
        self.assertEqual([d.kind for d in e.drain_pending_deltas()],["remove"])
        self.assertEqual(c.cost.wake_checks,1)
        self.assertTrue(verify_current_view(self.world,y.view,self.b,owner="owner").ok)
        direct=extract_path_view(self.world,self.p,self.b,owner="owner")
        self.assertEqual(set(y.view.edges),set(direct.view.edges))
        self.assertEqual(set(y.view.slots),set(direct.view.slots))

    def test_guards_only_resolved_once_and_counts_distinct_consumers(self):
        p=replace(self.p,paths=(PathSpec("one",("r","s"),("g","c")),
                               PathSpec("two",("t","s"),("g","b"))))
        v=head_seed(self.world,p,self.b)
        e=ProductDemand(p,emit_deltas=True)
        a=e.advance(v,10000)
        self.assertEqual(a.pending,(("a","g"),))
        self.assertEqual(e.pending_features(),((("a","g"),"guards",2),))
        self.assertEqual(e.drain_pending_deltas()[0].waiting_count,2)
        x=extend_view(self.world,v,a.pending,self.b,owner="owner")
        b=e.advance(x.view,10000,requested=a.pending)
        self.assertEqual(b.pending,(("a","r"),))
        y=extend_view(self.world,x.view,b.pending,self.b,owner="owner")
        c=e.advance(y.view,10000,requested=b.pending)
        self.assertEqual(c.pending,(("b","s"),))
        self.assertEqual(c.cost.guard_checks,0)
        z=extend_view(self.world,y.view,c.pending,self.b,owner="owner")
        d=e.advance(z.view,10000,requested=c.pending)
        self.assertTrue(d.closed)

    def test_partial_wake_and_no_pending_full_scan(self):
        e=ProductDemand(self.p)
        a=e.advance(self.view,10000)
        first=(a.pending[0],)
        x=extend_view(self.world,self.view,first,self.b,owner="owner")
        b=e.advance(x.view,10000,requested=first)
        self.assertEqual(b.cost.wake_checks,1)
        self.assertIn(a.pending[1],b.pending)
        self.assertIn(("b","s"),b.pending)
        # Second unchanged view cannot reprocess any closed prefix/waiting key.
        c=e.advance(x.view,10000)
        self.assertEqual(c.pending,b.pending)
        self.assertEqual(c.cost.wake_checks,0)
        self.assertEqual(c.cost.transition_checks,0)
        self.assertEqual(c.cost.product_states,0)

    def test_forged_monotone_prefix_or_unrequested_delta_refused(self):
        e=ProductDemand(self.p)
        a=e.advance(self.view,10000)
        x=extend_view(self.world,self.view,a.pending,self.b,owner="owner")
        e.advance(x.view,10000,requested=a.pending)
        bad=replace(x.view,edges=x.view.edges[1:])
        b=e.advance(bad,10000)
        self.assertEqual(b.status,"invalid_monotone_view")
        self.assertFalse(b.closed)
        e=ProductDemand(self.p)
        a=e.advance(self.view,10000)
        x=extend_view(self.world,self.view,a.pending,self.b,owner="owner")
        b=e.advance(x.view,10000,requested=())
        self.assertEqual(b.status,"invalid_monotone_view")

    def test_trusted_delta_exact_extender_and_foreign_prior_identity(self):
        e=ProductDemand(self.p,trusted_updates=True)
        a=e.advance(self.view,10000)
        x=extend_view(self.world,self.view,a.pending,self.b,owner="owner")
        b=e.advance(x.view,10000,requested=a.pending,previous_view=self.view)
        self.assertEqual(b.pending,(("b","s"),))
        y=extend_view(self.world,x.view,b.pending,self.b,owner="owner")
        c=e.advance(y.view,10000,requested=b.pending,previous_view=x.view)
        self.assertTrue(c.closed)
        bad=ProductDemand(self.p,trusted_updates=True)
        bad.advance(self.view,10000)
        r=bad.advance(x.view,10000,requested=a.pending,previous_view=replace(self.view))
        self.assertEqual(r.status,"invalid_monotone_view")

    def test_delta_only_mode_no_snapshot_and_depth_metadata(self):
        e=ProductDemand(self.p,emit_deltas=True,materialize_pending=False)
        a=e.advance(self.view,10000)
        self.assertEqual(a.pending,())
        self.assertEqual(a.pending_count,2)
        deltas=e.drain_pending_deltas()
        self.assertEqual({d.key for d in deltas},{("a","r"),("a","t")})
        self.assertTrue(all(d.min_remaining_hops==1 and d.max_depth==1 for d in deltas))
        targets=tuple(d.key for d in deltas)
        x=extend_view(self.world,self.view,targets,self.b,owner="owner")
        b=e.advance(x.view,10000,requested=targets)
        self.assertEqual(b.pending_count,1)
        p=e.pending_priority(("b","s"))
        self.assertEqual((p.waiting_count,p.min_remaining_hops,p.max_depth),(2,0,2))

    def test_pooled_zero_and_step_cap(self):
        full=ProductDemand(self.p).advance(self.view,10000)
        for cap in range(full.cost.work_units):
            s=ProductDemand(self.p).advance(self.view,cap)
            self.assertLessEqual(s.cost.work_units,cap)
            self.assertFalse(s.closed)
        zero=ProductDemand(self.p).advance(self.view,0)
        self.assertEqual(zero.cost.work_units,0)


class ActualHKBProductDemandTests(unittest.TestCase):
    def test_actual_closed_demand_then_independent_full_proof(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        core=load_core(path)
        for kind in ("homogeneous","branching","shared_prefix","guard_inactive",
                     "body_conflict","head_conflict","missing","repeated_role"):
            w,ls,q,p=make_fixture(core,kind,49501)
            v=head_seed(w,p,BASE,owner=p.owner)
            e=ProductDemand(p)
            requested=()
            for _ in range(10):
                step=e.advance(v,100000,requested=requested)
                if step.closed or step.conflict:
                    break
                self.assertTrue(step.pending,(kind,step.status))
                requested=step.pending
                v=extend_view(w,v,requested,BASE,owner=p.owner).view
            self.assertTrue(step.closed or step.conflict,(kind,step.status))
            self.assertTrue(verify_current_view(w,v,BASE,owner=p.owner).ok)
            result=reason(v,q,tuple(Rule.from_hkb(w,l,q.subject) for l in ls),
                          current_owner=p.owner,current_generation=w.version,
                          current_scope_version=w.scope_versions[p.context],
                          current_law_versions=w.scope_versions,budget=100000,
                          force_rules=True,shared_prefix=True)
            self.assertEqual(proof_class(result),oracle_class(core.read(w,ls,p.context,q.subject,
                                                                         budget=4096)),kind)


if __name__=="__main__":
    unittest.main()
