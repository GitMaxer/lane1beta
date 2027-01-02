"""Structural no-cache theorem and exact linear/trie closure parity."""
from dataclasses import replace
import os
import random
import unittest

from .extraction import ExtractionBudget, verify_current_view
from .path_extraction import PathSpec,extract_path_view
from .linear_path_extraction import linear_applicable,extract_linear_view
from .path_plan_verify import verify_path_plan
from .test_extraction import FixtureMap,Role,Fact
from .test_path_extraction import plan
from .benchmark_extraction import load_core
from .benchmark_path_extraction import make_fixture


class LinearPathTests(unittest.TestCase):
    def setUp(self):
        roles=(Role("r","N","N",False),Role("s","N","N",False),
               Role("t","N","N"),Role("h","N","N",False),Role("g","N","N"))
        facts=(Fact("ab","ctx","a","r","b","1"),Fact("ac","ctx","a","r","c","2"),
               Fact("bd","ctx","b","s","d","3"),Fact("cd","ctx","c","s","d","4"),
               Fact("de","ctx","d","t","e","5"),Fact("ag","ctx","a","g","e","6"))
        self.world=FixtureMap({x:"N" for x in "abcde"},roles,facts)
        self.plan=plan(self.world,(PathSpec("law",("r","s","t"),("g","e")),))
        self.budget=ExtractionBudget(max_work_units=10000)

    def test_exact_convergence_no_duplicate_slot_reads(self):
        self.assertTrue(linear_applicable(self.plan))
        t=extract_path_view(self.world,self.plan,self.budget,owner="owner")
        before=len(self.world.calls)
        l=extract_linear_view(self.world,self.plan,self.budget,owner="owner")
        calls=self.world.calls[before:]
        self.assertEqual(len(calls),len(set(calls)))
        self.assertTrue(l.complete and t.complete)
        self.assertEqual((l.view.edges,l.view.slots),(t.view.edges,t.view.slots))
        self.assertEqual(l.view.cost.lookups,t.view.cost.lookups)
        self.assertEqual(l.plan_cost.trie_steps,0)
        self.assertEqual(l.plan_cost.cache_checks,0)
        self.assertEqual(t.work_units-l.work_units,t.plan_cost.trie_steps+t.plan_cost.cache_checks)
        v=verify_path_plan(self.world,self.plan,l,self.budget,owner="owner",
                           expected_plan_digest=self.plan.digest,expected_receipt=l.receipt)
        self.assertTrue(v.ok and v.independently_closed)

    def test_repeated_prefix_overlap_requires_general_trie(self):
        for p in (replace(self.plan,paths=(PathSpec("law",("r","r")),)),
                  replace(self.plan,paths=(PathSpec("law",("r","s"),("r","b")),)),
                  replace(self.plan,paths=self.plan.paths+(PathSpec("other",("r","t")),))):
            self.assertFalse(linear_applicable(p))
            with self.assertRaises(ValueError):
                extract_linear_view(self.world,p,self.budget,owner="owner")

    def test_exact_pooled_cap_and_atomic_conflict(self):
        l=extract_linear_view(self.world,self.plan,self.budget,owner="owner")
        t=extract_path_view(self.world,self.plan,self.budget,owner="owner")
        capped=replace(self.budget,max_work_units=l.work_units)
        self.assertTrue(extract_linear_view(self.world,self.plan,capped,owner="owner").complete)
        self.assertFalse(extract_path_view(self.world,self.plan,capped,owner="owner").complete)
        for cap in range(l.work_units):
            v=extract_linear_view(self.world,self.plan,replace(self.budget,max_work_units=cap),
                                  owner="owner")
            self.assertFalse(v.complete)
            self.assertLessEqual(v.work_units,cap)
            self.assertTrue(verify_current_view(self.world,v.view,self.budget,owner="owner").ok)

    def test_random_distinct_role_exact_parity(self):
        for seed in range(60):
            rng=random.Random(seed+9751)
            entities={str(i):"N" for i in range(10)}
            roles=(Role("r","N","N",False),Role("s","N","N",False),
                   Role("t","N","N"),Role("h","N","N",False))
            fs=tuple(Fact(f"k{i:03}","ctx",str(rng.randrange(10)),rng.choice(("r","s","t")),
                          str(rng.randrange(10)),str(rng.randrange(4))) for i in range(70))
            world=FixtureMap(entities,roles,fs)
            p=plan(world,(PathSpec("law",("r","s","t")),),subject="0")
            t=extract_path_view(world,p,self.budget,owner="owner")
            l=extract_linear_view(world,p,self.budget,owner="owner")
            self.assertTrue(t.complete and l.complete)
            self.assertEqual((t.view.edges,t.view.slots),(l.view.edges,l.view.slots),seed)
            self.assertEqual(t.work_units-l.work_units,t.plan_cost.trie_steps+t.plan_cost.cache_checks)
            self.assertTrue(verify_path_plan(world,p,l,self.budget,owner="owner",
                                            expected_plan_digest=p.digest).ok)


class ActualHKBLinearPathTests(unittest.TestCase):
    def test_actual_map_and_authorized_plan(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        core=load_core(path)
        for kind in ("heterogeneous","branching","body_conflict","guard_inactive"):
            world,laws,query,p=make_fixture(core,kind,37999)
            l=extract_linear_view(world,p,ExtractionBudget(max_work_units=10000),
                                  owner=p.owner)
            v=verify_path_plan(world,p,l,ExtractionBudget(max_work_units=10000),
                               owner=p.owner,expected_plan_digest=p.digest,expected_laws=laws)
            self.assertTrue(v.ok and v.independently_closed,kind)


if __name__=="__main__":
    unittest.main()
