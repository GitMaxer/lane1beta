"""Explicit fact-only intent, complete competitors, current exact closure."""
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog
from .fact_dispatch import FactOnlyQuery,FactBudget,read_fact_only,verify_fact_only,verify_fact_only_raw


class ActualFactDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:raise unittest.SkipTest("use pinned actual HKB core")
        cls.c=load_core(path);cls.b=bind_hkb_read(cls.c.read)
    def setUp(self):
        c=self.c
        roles=(c.Role("h","N","N",True),c.Role("p","N","N",True),c.Role("g","N","N",True))
        self.w=c.Map({x:"N" for x in "abcde"},roles,(
            c.Fact("h-a","ctx","a","h","b","s1"),
            c.Fact("p-a","ctx","a","p","c","s2"),
            c.Fact("guard","ctx","a","g","e","s3"),
            c.Fact("other-scope","other","a","h","d","s4")))
        self.laws=(c.Law("active",("p",),"h",("g","e")),
                   c.Law("inactive",("p",),"h",("g","d")),
                   c.Law("stale",("p",),"h",fit_versions=(("ctx","old"),)))
        self.pin=caller_catalog_pin(self.b,self.w,self.laws,owner="owner",context="ctx")[0]
        self.catalog=issue_law_catalog(self.b,self.w,self.laws,self.pin).catalog
        self.q=FactOnlyQuery("a","h","observed_fact_only")
    def read(self,w=None,cat=None,pin=None,q=None,budget=FactBudget()):
        return read_fact_only(cat or self.catalog,w or self.w,pin or self.pin,q or self.q,budget)
    def verify(self,r,budget=FactBudget()):
        return verify_fact_only(self.catalog,self.w,self.pin,self.q,r,budget)
    def test_explicit_intent_no_inference_and_all_competitors_exposed(self):
        r=self.read()
        self.assertEqual(r.status,"observed")
        self.assertEqual(r.competing_law_keys,("active","inactive","stale"))
        self.assertEqual(tuple(e.object for e in r.observations),("b",))
        self.assertFalse(r.logical_conclusion_qualified)
        self.assertFalse(r.laws_evaluated)
        self.assertFalse(r.execution_permitted)
        self.assertTrue(self.verify(r).ok)
        self.assertTrue(verify_fact_only_raw(self.b,self.w,self.laws,self.pin,self.q,r,FactBudget(max_work_units=1000)).ok)
        self.assertEqual(self.read(q=replace(self.q,intent="relation")).status,"refused")
    def test_functional_conflict_atomic_group_and_multisource(self):
        w=self.w.revise(add=(self.c.Fact("h-other","ctx","a","h","c","s5"),))
        p=caller_catalog_pin(self.b,w,self.laws,owner="owner",context="ctx")[0]
        cat=issue_law_catalog(self.b,w,self.laws,p).catalog
        r=self.read(w,cat,p)
        self.assertEqual(r.status,"conflict")
        self.assertEqual(set(e.object for e in r.observations),{"b","c"})
        self.assertTrue(verify_fact_only(cat,w,p,self.q,r).ok)
        self.assertEqual(self.read(w,cat,p,budget=FactBudget(max_rows=1)).status,"deferred")
        w=self.w.revise(add=(self.c.Fact("h-duplicate","ctx","a","h","b","s5"),))
        p=caller_catalog_pin(self.b,w,self.laws,owner="owner",context="ctx")[0]
        cat=issue_law_catalog(self.b,w,self.laws,p).catalog
        r=self.read(w,cat,p)
        self.assertEqual(r.status,"observed")
        self.assertEqual({e.source for e in r.observations},{"s1","s5"})
    def test_missing_open_world_wrong_type_and_snapshot(self):
        r=self.read(q=replace(self.q,subject="e"))
        self.assertEqual(r.status,"missing")
        self.assertEqual(r.observations,())
        self.assertFalse(r.logical_conclusion_qualified)
        self.assertEqual(self.read(q=replace(self.q,subject="unknown")).status,"refused")
        w=self.w.revise(retract=("h-a",))
        self.assertEqual(self.read(w=w).status,"refused")
        self.assertEqual(read_fact_only(None,self.w,self.pin,self.q).status,"refused")
    def test_adversarial_receipt_omission_wrong_source_and_false_truth(self):
        r=self.read()
        for bad in (replace(r,competing_law_keys=r.competing_law_keys[:-1]),
                    replace(r,logical_conclusion_qualified=True),
                    replace(r,laws_evaluated=True),
                    replace(r,observations=()),
                    replace(r,observations=(replace(r.observations[0],source="forged"),)),
                    replace(r,status="missing"),
                    replace(r,pin=replace(self.pin,scope_version="fake"))):
            self.assertFalse(self.verify(bad).ok)
            self.assertFalse(verify_fact_only_raw(self.b,self.w,self.laws,self.pin,self.q,bad,
                                                   FactBudget(max_work_units=1000)).ok)
        self.assertFalse(verify_fact_only_raw(self.b,self.w,self.laws[:-1],self.pin,self.q,r,
                                               FactBudget(max_work_units=1000)).ok)
    def test_exact_pooled_caps_and_empty_no_partial(self):
        r=self.read();v=self.verify(r)
        self.assertTrue(v.ok)
        for cap in range(r.work_units):
            x=self.read(budget=FactBudget(max_work_units=cap))
            self.assertFalse(x.complete_observation_slot);self.assertEqual(x.observations,())
            self.assertLessEqual(x.work_units,cap)
        self.assertTrue(self.read(budget=FactBudget(max_work_units=r.work_units)).complete_observation_slot)
        for cap in range(v.work_units):
            self.assertFalse(self.verify(r,FactBudget(max_work_units=cap)).ok)
        self.assertTrue(self.verify(r,FactBudget(max_work_units=v.work_units)).ok)
        self.assertEqual(self.read(budget=FactBudget(max_nodes=1)).status,"deferred")
        self.assertEqual(self.read(budget=FactBudget(max_competing_laws=2)).status,"deferred")
    def test_warm_unindexed_catalog_competitors_same(self):
        cat=issue_law_catalog(self.b,self.w,self.laws,self.pin,indexed=False).catalog
        r=self.read(cat=cat)
        self.assertEqual(r.competing_law_keys,self.read().competing_law_keys)
        self.assertTrue(verify_fact_only(cat,self.w,self.pin,self.q,r).ok)
