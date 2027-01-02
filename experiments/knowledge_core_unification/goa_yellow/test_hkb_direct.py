"""Actual source-pinned HKB direct baseline; no upstream code vendored."""
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import DirectBudget, bind_hkb_read, direct_hkb_read
from .extraction import StaleSnapshot
from .test_extraction import sample


class ActualHKBDirectTests(unittest.TestCase):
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
        self.law=c.Law("L",("r","s"),"h",("r","b"),
                       fit_versions=(("ctx",self.world.scope_versions["ctx"]),))
        self.budget=DirectBudget()

    def pull(self,budget=None,laws=None,world=None,**kwargs):
        w=world or self.world
        config=dict(owner="owner",generation=w.version,
                    expected_scope_version=w.scope_versions["ctx"])
        config.update(kwargs)
        return direct_hkb_read(self.binding,w,laws or (self.law,),"ctx","a",
                               budget or self.budget,**config)

    def test_exact_upstream_answer_and_current_provenance(self):
        before=self.world.dump()
        r=self.pull()
        self.assertEqual(r.status,"returned")
        self.assertEqual(r.answer,self.core.read(self.world,(self.law,),"ctx","a"))
        self.assertEqual(r.answer.status,"inferred")
        self.assertEqual(r.answer.values,("d",))
        self.assertEqual({e.id for e in r.observations},{"a-r-b","b-s-d"})
        self.assertEqual(r.answer.traces[0].dependencies,{e.id for e in r.observations})
        self.assertFalse(r.internal_proof_metered)
        self.assertFalse(r.execution_permitted)
        self.assertEqual(before,self.world.dump())

    def test_upstream_support_and_independence_preserved_not_reinterpreted(self):
        head=self.core.Fact("h-observed","ctx","a","h","d","independent")
        w=self.world.revise(add=(head,))
        law=self.core.Law("L",("r","s"),"h",("r","b"),
                          fit_versions=(("ctx",w.scope_versions["ctx"]),))
        r=self.pull(laws=(law,),world=w)
        expected=self.core.read(w,(law,),"ctx","a")
        self.assertEqual(r.answer,expected)
        self.assertEqual(r.answer.status,"supported")
        self.assertTrue(r.answer.traces[0].independent)

    def test_visible_work_exact_boundary_and_zero(self):
        full=self.pull()
        exact=self.pull(replace(self.budget,max_visible_units=full.cost.visible_units))
        self.assertEqual(exact.answer,full.answer)
        for cap in range(full.cost.visible_units):
            r=self.pull(replace(self.budget,max_visible_units=cap))
            self.assertLessEqual(r.cost.visible_units,cap)
            self.assertIsNone(r.answer)
            self.assertEqual(r.status,"deferred")
        zero=self.pull(replace(self.budget,max_visible_units=0))
        self.assertEqual(zero.cost.visible_units,0)
        self.assertEqual(zero.observations,())

    def test_atomic_row_exposure_refusal_not_partial_answer(self):
        w,_=sample(self.core.Map,self.core.Role,self.core.Fact)
        law=self.core.Law("L",("r","s"),"h")
        r=self.pull(replace(self.budget,max_rows_per_slot=1),laws=(law,),world=w)
        self.assertEqual(r.status,"deferred")
        self.assertEqual(r.reason,"row_exposure_budget")
        self.assertEqual(r.cost.lookup_calls,1)
        self.assertEqual(r.cost.rows_exposed,0)
        self.assertEqual(r.cost.capture_rows_checked,0)
        self.assertIsNone(r.answer)
        self.assertEqual(r.observations,())

    def test_later_abort_no_partial_upstream_answer(self):
        r=self.pull(replace(self.budget,max_lookups=1))
        self.assertEqual(r.status,"deferred")
        self.assertEqual(r.reason,"lookup_budget")
        self.assertIsNone(r.answer)
        self.assertEqual({e.id for e in r.observations},{"a-r-b"})

    def test_trace_reference_cap_is_post_materialization(self):
        r=self.pull(replace(self.budget,max_trace_refs=0))
        self.assertEqual(r.status,"deferred")
        self.assertEqual(r.reason,"trace_reference_budget")
        self.assertGreater(r.cost.trace_checks,0)
        self.assertEqual(r.cost.trace_rows_checked,0)
        self.assertIsNone(r.answer)
        self.assertFalse(r.internal_proof_metered)

    def test_actual_hkb_branch_cap_and_conflict_status(self):
        c=self.core
        entities={x:"N" for x in "abc"}
        roles=(c.Role("r","N","N",False),c.Role("h","N","N",False))
        facts=(c.Fact("x","ctx","a","r","b","s1"),
               c.Fact("y","ctx","a","r","c","s2"))
        w=c.Map(entities,roles,facts)
        law=c.Law("L",("r",),"h")
        r=self.pull(replace(self.budget,max_states_per_law=1),laws=(law,),world=w)
        self.assertEqual(r.status,"returned")
        self.assertEqual(r.answer,c.read(w,(law,),"ctx","a",budget=1))
        self.assertEqual(r.answer.status,"deferred")
        self.assertEqual(r.trace_count_upper_bound,1)
        self.assertFalse(r.internal_proof_metered)
        w,_=sample(c.Map,c.Role,c.Fact)
        law=c.Law("L",("r","s"),"h")
        r=self.pull(laws=(law,),world=w)
        self.assertEqual(r.answer,c.read(w,(law,),"ctx","a"))
        self.assertEqual(r.answer.status,"map_conflict")

    def test_stale_plan_and_scope(self):
        w=self.world.revise(retract=("b-s-d",))
        r=self.pull(world=w)  # law fit pin stale; upstream decides
        self.assertEqual(r.answer.status,"stale_law")
        self.assertEqual(r.answer,self.core.read(w,(self.law,),"ctx","a"))
        with self.assertRaises(StaleSnapshot):
            self.pull(world=w,generation=self.world.version)

    def test_binding_forgery_and_post_binding_mutation_refused(self):
        with self.assertRaises(ValueError):
            bind_hkb_read(lambda:None)
        bad=replace(self.binding,read_fn=lambda *args:None)
        with self.assertRaises(ValueError):
            direct_hkb_read(bad,self.world,(self.law,),"ctx","a",self.budget,
                            owner="owner",generation=self.world.version)
        original=self.core.inspect
        try:
            self.core.inspect=lambda *args:()
            with self.assertRaises(ValueError):
                self.pull()
        finally:
            self.core.inspect=original

    def test_shape_caps_preflight(self):
        r=self.pull(replace(self.budget,max_states_per_law=0))
        self.assertEqual(r.status,"deferred")
        self.assertEqual(r.cost.visible_units,0)
        r=self.pull(replace(self.budget,max_laws=0),laws=(object(),))
        self.assertEqual(r.status,"deferred")
        self.assertEqual(r.cost.visible_units,0)


if __name__=="__main__":
    unittest.main()
