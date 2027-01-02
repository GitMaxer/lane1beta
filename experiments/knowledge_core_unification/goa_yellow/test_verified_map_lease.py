"""Actual immutable HKB query lease, revisions, tamper and relaxation tests."""
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import (ExtractionBudget,GraphRequest,extract_view,extend_view,verify_current_view)
from .verified_map_lease import QueryToken,issue_verified_lease
from .test_extraction import sample


class ActualVerifiedMapLeaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            raise unittest.SkipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        cls.core=load_core(path)
        cls.binding=bind_hkb_read(cls.core.read)

    def setUp(self):
        c=self.core
        self.world,_=sample(c.Map,c.Role,c.Fact)
        self.world=self.world.revise(retract=("a-r-c",))
        self.budget=ExtractionBudget(max_work_units=10000)
        q=GraphRequest("owner",self.world.version,"ctx",("h",),subjects=("a",),
                       domain_dispatch=False)
        view=extract_view(self.world,q,self.budget,owner="owner")
        self.view=replace(view,roles=("h","r","s"),complete=False,reason="head_only_seed")
        self.token=QueryToken("query-one")

    def issue(self,world=None,view=None,budget=None,token=None):
        return issue_verified_lease(self.binding,world or self.world,view or self.view,
                                    budget or self.budget,owner="owner",token=token or self.token)

    def extend(self,lease,targets,world=None,token=None,view=None,budget=None):
        return lease.extend(world or self.world,targets,budget or self.budget,owner="owner",
                            token=token or self.token,expected_view=view or lease.view)

    def final(self,lease,budget=None):
        return lease.finalize(self.world,budget or self.budget,owner="owner",
                              token=self.token,expected_view=lease.view)

    def test_exact_incremental_slots_and_final_reverification(self):
        issue=self.issue()
        self.assertEqual(issue.status,"issued")
        lease=issue.lease
        ordinary=extend_view(self.world,self.view,(("a","r"),),self.budget,owner="owner")
        x=self.extend(lease,(("a","r"),))
        self.assertEqual(x.status,"extended")
        self.assertEqual((x.view.slots,x.view.edges),(ordinary.view.slots,ordinary.view.edges))
        self.assertEqual(x.cost.lookups,1)
        self.assertEqual(ordinary.verification.lookups,1)
        y=self.extend(lease,(("b","s"),))
        ordinary=extend_view(self.world,ordinary.view,(("b","s"),),self.budget,owner="owner")
        self.assertEqual((y.view.slots,y.view.edges),(ordinary.view.slots,ordinary.view.edges))
        self.assertEqual(y.cost.lookups,1)
        self.assertEqual(ordinary.verification.lookups,2)
        final=self.final(lease)
        self.assertTrue(final.ok)
        self.assertEqual(final.verification.lookups,3)
        self.assertFalse(final.execution_permitted)
        self.assertEqual(self.extend(lease,(("a","r"),)).reason,"lease_closed")

    def test_foreign_token_view_and_same_version_map_identity(self):
        lease=self.issue().lease
        x=self.extend(lease,(("a","r"),),token=QueryToken("query-one"))
        self.assertEqual(x.reason,"foreign_query")  # same digest, different token
        x=self.extend(lease,(("a","r"),),view=replace(lease.view))
        self.assertEqual(x.reason,"foreign_view")  # same digest, different object
        clone=self.core.Map.load(self.world.dump())
        self.assertEqual(clone.version,self.world.version)
        self.assertIsNot(clone,self.world)
        x=self.extend(lease,(("a","r"),),world=clone)
        self.assertEqual(x.reason,"stale_owner_snapshot")
        self.assertEqual(x.cost.lookups,0)
        self.assertEqual(self.extend(lease,(("a","r"),)).reason,"lease_closed")

    def test_revision_and_receipt_mutation_refusal(self):
        lease=self.issue().lease
        revised=self.world.revise(retract=("b-s-d",))
        x=self.extend(lease,(("a","r"),),world=revised)
        self.assertEqual(x.reason,"stale_owner_snapshot")
        lease=self.issue().lease
        # Simulate hostile in-process mutation of the delivered frozen view.
        # This is not a supported user action; digest detects accidental or
        # hostile receipt mutation, not arbitrary trusted-runtime monkeypatch.
        object.__setattr__(lease.view,"reason","tampered")
        x=self.extend(lease,(("a","r"),))
        self.assertEqual(x.reason,"mutated_verified_receipt")
        self.assertEqual(x.cost.lookups,0)

    def test_issue_extend_final_caps_and_new_subject_not_same_round(self):
        full=self.issue()
        for cap in range(full.work_units):
            i=self.issue(budget=replace(self.budget,max_work_units=cap))
            self.assertLessEqual(i.work_units,cap)
            self.assertIsNone(i.lease)
        i=self.issue(budget=replace(self.budget,max_work_units=full.work_units))
        self.assertEqual(i.status,"issued")
        x=self.extend(i.lease,(("a","r"),("b","s")))
        self.assertEqual(x.status,"partial")
        self.assertIn("unreachable_or_undeclared_target",x.reason)
        self.assertNotIn(("b","s"),{(s.subject,s.predicate) for s in x.view.slots})
        y=self.extend(i.lease,(("b","s"),))
        self.assertEqual(y.status,"extended")
        f=self.final(i.lease)
        self.assertTrue(f.ok)
        # Exact combined incremental caps never overspend.
        full_ext=self.extend(full.lease,(("a","r"),))
        for cap in range(full_ext.work_units):
            lease=self.issue().lease
            x=self.extend(lease,(("a","r"),),budget=replace(self.budget,max_work_units=cap))
            self.assertLessEqual(x.work_units,cap)
            self.assertNotEqual(x.status,"extended")

    def test_final_bound_complete_view_and_reserve_low_cap_stale(self):
        for dispatch in (False,True):
            q=GraphRequest("owner",self.world.version,"ctx",("r","s","h"),2,
                           subjects=("a",),domain_dispatch=dispatch)
            v=extract_view(self.world,q,self.budget,owner="owner")
            self.assertTrue(v.complete)
            lease=self.issue(view=v).lease
            bound=lease.final_work_bound()
            actual=self.final(lease)
            self.assertTrue(actual.ok)
            self.assertEqual(actual.work_units,bound)
        lease=self.issue().lease
        revised=self.world.revise(retract=("b-s-d",))
        x=lease.extend(revised,(("a","r"),),self.budget,owner="owner",token=self.token,
                       expected_view=lease.view,max_total_work_units=0,reserve_final=True)
        self.assertEqual(x.status,"refused")
        self.assertEqual(x.reason,"stale_owner_snapshot")
        self.assertEqual(x.cost.lookups,0)

    def test_exact_dynamic_final_reserve_prevents_overadmission(self):
        base=self.issue().lease
        current_bound=base.final_work_bound()
        # The cost formula is exact on this independently verified incomplete
        # view; after a new group it protects the larger final verification.
        check=self.final(base)
        self.assertTrue(check.ok)
        self.assertEqual(check.work_units,current_bound)
        for cap in range(current_bound,current_bound+80):
            lease=self.issue().lease
            x=lease.extend(self.world,(("a","r"),),self.budget,owner="owner",
                            token=self.token,expected_view=lease.view,
                            max_total_work_units=cap,reserve_final=True)
            self.assertLessEqual(x.work_units,cap)
            self.assertGreaterEqual(cap-x.work_units,lease.final_work_bound(),cap)
            f=lease.finalize(self.world,replace(self.budget,max_work_units=cap-x.work_units),
                             owner="owner",token=self.token,expected_view=lease.view)
            self.assertTrue(f.ok,(cap,x.status,x.reason,f.reason))
            self.assertEqual(f.work_units,lease.final_work_bound())

    def test_relaxation_propagates_shorter_paths_and_is_atomic(self):
        c=self.core
        entities={n:"N" for n in "abcde"}
        roles=tuple(c.Role(r,"N","N") for r in ("r","shortcut"))
        fs=tuple(c.Fact("e"+str(i),"ctx",s,"r",o,"src")
                 for i,(s,o) in enumerate(zip("abcd","bcde")))
        fs+=(c.Fact("shortcut","ctx","a","shortcut","d","src"),)
        w=c.Map(entities,roles,fs)
        q=GraphRequest("owner",w.version,"ctx",("r",),4,subjects=("a",))
        view=extract_view(w,q,self.budget,owner="owner")
        view=replace(view,roles=("r","shortcut"),complete=False,reason="initial_path")
        issue=self.issue(world=w,view=view)
        lease=issue.lease
        short=self.extend(lease,(("a","shortcut"),),world=w,
                          budget=replace(self.budget,max_work_units=8))
        self.assertEqual(short.status,"partial")
        self.assertIs(short.view,view)
        x=self.extend(lease,(("a","shortcut"),),world=w)
        self.assertEqual(x.status,"extended")
        self.assertGreater(x.lease_cost.reachability_steps,1)
        final=lease.finalize(w,self.budget,owner="owner",token=self.token,expected_view=x.view)
        self.assertTrue(final.ok)
        self.assertEqual(dict(final.verification.reached)["d"],1)
        self.assertEqual(dict(final.verification.reached)["e"],2)


if __name__=="__main__":
    unittest.main()
