"""Actual local conflict witnesses: directed reachability, guard and tamper."""
from dataclasses import replace
import os
import unittest

from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .extraction import ExtractionBudget,GraphRequest,extract_view,extend_view,verify_current_view
from .path_extraction import PathPlan,PathSpec,extract_path_view
from .conflict_refusal import (find_conflict_witness,verify_conflict_witness,
                               admit_current_conflict)
from .proofs import Query
from .demand_read import demand_read_hkb


class ActualConflictRefusalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            raise unittest.SkipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        cls.core=load_core(path);cls.binding=bind_hkb_read(cls.core.read)

    def setUp(self):
        c=self.core
        self.entities={x:"N" for x in "abcdef"}
        self.roles=(c.Role("r","N","N"),c.Role("s","N","N"),
                    c.Role("t","N","N"),c.Role("h","N","N"),
                    c.Role("g","N","N"),c.Role("noise","N","N"))
        self.facts=(c.Fact("ab","ctx","a","r","b","src1"),
                    c.Fact("bc","ctx","b","s","c","src2"),
                    c.Fact("bd","ctx","b","s","d","src3"),
                    c.Fact("ae","ctx","a","g","e","guard"),
                    c.Fact("noise","ctx","a","noise","f","noise"),
                    c.Fact("fc","ctx","f","s","c","src4"),
                    c.Fact("fd","ctx","f","s","d","src5"))
        self.world=c.Map(self.entities,self.roles,self.facts)
        self.law=c.Law("L",("r","s","t"),"h",("g","e"),
                       fit_versions=(("ctx",self.world.scope_versions["ctx"]),))
        self.p=PathPlan("owner",self.world.version,"ctx","a","h",(PathSpec.from_hkb(self.law),),
                        self.world.scope_versions["ctx"])
        self.b=ExtractionBudget(max_work_units=10000)
        self.v=extract_path_view(self.world,self.p,self.b,owner="owner").view

    def find(self,target=("b","s"),view=None,plan=None,cap=10000):
        p=plan or self.p
        return find_conflict_witness(view or self.v,p,target,cap,expected_plan_digest=p.digest)

    def admit(self,target=("b","s"),view=None,plan=None,laws=None,world=None,budget=None):
        p=plan or self.p
        return admit_current_conflict(self.binding,world or self.world,laws or (self.law,),p,
                                      view or self.v,target,budget or self.b,owner="owner",
                                      expected_plan_digest=p.digest)

    def test_exact_body_prefix_guard_and_actual_local_refusal(self):
        r=self.find()
        self.assertIsNotNone(r.witness)
        w=r.witness
        self.assertEqual(w.kind,"body")
        self.assertEqual(w.law_id,"L")
        self.assertEqual([(h.subject,h.predicate,h.object) for h in w.prefix],[("a","r","b")])
        self.assertEqual({e.id for e in w.prefix[0].receipts},{"ab"})
        self.assertEqual({e.id for e in w.guard_receipts},{"ae"})
        self.assertEqual({e.id for e in w.conflict_receipts},{"bc","bd"})
        self.assertTrue(verify_conflict_witness(self.v,self.p,w,10000,
                                               expected_plan_digest=self.p.digest)[0])
        admitted=self.admit()
        self.assertIsNotNone(admitted.refusal)
        self.assertEqual(admitted.refusal.status,"refused")
        self.assertFalse(admitted.refusal.complete)
        self.assertFalse(admitted.refusal.execution_permitted)
        self.assertEqual(admitted.refusal.certificate_kind,"local_conditional_conflict")
        self.assertEqual(self.core.read(self.world,(self.law,),"ctx","a").status,"map_conflict")

    def test_irrelevant_conflict_reachable_only_by_unapproved_role(self):
        # The irrelevant f.s clash is actually current and locally reached
        # through noise, but not through the authorized r/s/t prefix.
        req=GraphRequest("owner",self.world.version,"ctx",("r","s","t","g","h","noise"),2,
                         subjects=("a",))
        v=extract_view(self.world,req,self.b,owner="owner")
        self.assertTrue(verify_current_view(self.world,v,self.b,owner="owner").ok)
        self.assertTrue(any((s.subject,s.predicate)==("f","s") and s.status=="conflict"
                            for s in v.slots))
        self.assertIsNone(self.find(("f","s"),v).witness)
        self.assertIsNone(self.admit(("f","s"),v).refusal)

    def test_inactive_or_missing_guard_never_qualifies_body_conflict(self):
        req=GraphRequest("owner",self.world.version,"ctx",("r","s","t","g","h"),2,
                         subjects=("a",))
        v=extract_view(self.world,req,self.b,owner="owner")
        bad=replace(self.p,paths=(replace(self.p.paths[0],guard=("g","f")),))
        self.assertIsNone(self.find(("b","s"),v,bad).witness)
        # Truncation/absence of guard cannot be interpreted as active.
        missing=replace(v,edges=tuple(e for e in v.edges if e.id!="ae"),
                        slots=tuple(s for s in v.slots if (s.subject,s.predicate)!=("a","g")),
                        complete=False)
        self.assertIsNone(self.find(("b","s"),missing).witness)

    def test_tampered_prefix_guard_conflict_receipts_refused(self):
        w=self.find().witness
        bad=replace(w,prefix=(replace(w.prefix[0],object="f"),))
        self.assertFalse(verify_conflict_witness(self.v,self.p,bad,10000,
                                                expected_plan_digest=self.p.digest)[0])
        bad=replace(w,guard_receipts=())
        self.assertFalse(verify_conflict_witness(self.v,self.p,bad,10000,
                                                expected_plan_digest=self.p.digest)[0])
        bad=replace(w,conflict_receipts=w.conflict_receipts[:1])
        self.assertFalse(verify_conflict_witness(self.v,self.p,bad,10000,
                                                expected_plan_digest=self.p.digest)[0])
        bad=replace(w,law_id="invented")
        self.assertFalse(verify_conflict_witness(self.v,self.p,bad,10000,
                                                expected_plan_digest=self.p.digest)[0])

    def test_atomic_truncated_group_nonfunctional_not_conflict(self):
        req=GraphRequest("owner",self.world.version,"ctx",("r","s","t","g","h"),2,
                         subjects=("a",))
        v=extract_view(self.world,req,replace(self.b,max_rows=2),owner="owner")
        self.assertIsNone(self.find(("b","s"),v).witness)
        c=self.core
        roles=tuple(replace(r,functional=False) if r.name=="s" else r for r in self.roles)
        world=c.Map(self.entities,roles,self.facts)
        law=replace(self.law,fit_versions=(("ctx",world.scope_versions["ctx"]),))
        p=replace(self.p,generation=world.version,expected_scope_version=world.scope_versions["ctx"],
                  paths=(PathSpec.from_hkb(law),))
        v=extract_path_view(world,p,self.b,owner="owner").view
        self.assertIsNone(self.find(("b","s"),v,p).witness)

    def test_pooled_budget_and_stale_pin(self):
        r=self.admit()
        self.assertIsNotNone(r.refusal)
        for cap in range(r.work_units):
            x=self.admit(budget=replace(self.b,max_work_units=cap))
            self.assertLessEqual(x.work_units,cap)
            self.assertIsNone(x.refusal)
        exact=self.admit(budget=replace(self.b,max_work_units=r.work_units))
        self.assertIsNotNone(exact.refusal)
        bad=replace(self.law,fit_versions=(("ctx","old"),))
        p=replace(self.p,paths=(PathSpec.from_hkb(bad),))
        r=self.admit(plan=p,laws=(bad,))
        self.assertIsNone(r.refusal)
        self.assertEqual(r.reason,"stale_law_pin")

    def test_guard_conflict_and_local_head_conflict_distinct(self):
        c=self.core
        w=self.world.revise(add=(c.Fact("ag2","ctx","a","g","f","other"),))
        law=replace(self.law,fit_versions=(("ctx",w.scope_versions["ctx"]),))
        p=replace(self.p,generation=w.version,expected_scope_version=w.scope_versions["ctx"],
                  paths=(PathSpec.from_hkb(law),))
        v=extract_path_view(w,p,self.b,owner="owner").view
        r=self.admit(("a","g"),v,p,(law,),w)
        self.assertEqual(r.refusal.witness.kind,"guard")
        self.assertEqual(w.version,r.refusal.witness.generation)
        self.assertEqual(c.read(w,(law,),"ctx","a").status,"map_conflict")
        # A contradictory head is a valid local refusal even if an inactive
        # body means HKB.read's global law status is unknown. Do not equate.
        w=self.world.revise(add=(c.Fact("h1","ctx","a","h","d","x"),
                                 c.Fact("h2","ctx","a","h","f","y")))
        law=replace(self.law,guard=("g","f"),fit_versions=(("ctx",w.scope_versions["ctx"]),))
        p=replace(self.p,generation=w.version,expected_scope_version=w.scope_versions["ctx"],
                  paths=(PathSpec.from_hkb(law),))
        v=extract_path_view(w,p,self.b,owner="owner").view
        r=self.admit(("a","h"),v,p,(law,),w)
        self.assertEqual(r.refusal.witness.kind,"head")
        self.assertEqual(r.refusal.certificate_kind,"local_conditional_conflict")
        self.assertEqual(c.read(w,(law,),"ctx","a").status,"unknown")

    def test_demand_runner_minimal_refusal_no_full_positive_claim(self):
        r=demand_read_hkb(self.binding,self.world,Query("a","h"),(self.law,),
                          owner="owner",context="ctx",budget=10000,shape=self.b,
                          guard_mode="interleaved",minimal_conflict=True)
        self.assertTrue(r.final_verified)
        self.assertEqual(r.stop,"minimal_local_refusal")
        self.assertEqual(r.result.witness.conflict_slot,("b","s"))
        self.assertEqual(r.proof_evaluations,0)
        self.assertEqual(r.conflict_evaluations,1)
        self.assertFalse(r.result.complete)


if __name__=="__main__":
    unittest.main()
