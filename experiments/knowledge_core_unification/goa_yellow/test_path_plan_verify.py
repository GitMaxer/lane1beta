"""Independent completeness verification and adversarial declaration tests."""
from dataclasses import replace
import os
import unittest

from .extraction import ExtractionBudget, verify_current_view
from .path_extraction import PathPlan, PathSpec, PlanLimits, extract_path_view
from .path_plan_verify import verify_path_plan
from .benchmark_extraction import load_core
from .test_extraction import FixtureMap, Role, Fact, sample
from .test_path_extraction import plan


class PathPlanVerifyTests(unittest.TestCase):
    def setUp(self):
        # A nonfunctional branch followed by a functional step with two
        # independently observed endpoints; nonfunctional head permits both.
        self.roles=(Role("r","N","N",False),Role("s","N","N"),
                    Role("g","N","N"),Role("h","N","N",False))
        self.facts=(Fact("ab","ctx","a","r","b","1"),
                    Fact("ac","ctx","a","r","c","2"),
                    Fact("bd","ctx","b","s","d","3"),
                    Fact("ce","ctx","c","s","e","4"),
                    Fact("ag","ctx","a","g","d","5"))
        self.world=FixtureMap({x:"N" for x in "abcde"},self.roles,self.facts)
        self.plan=plan(self.world,(PathSpec("law",("r","s"),("g","d")),))
        self.budget=ExtractionBudget(max_work_units=10000)
        self.result=extract_path_view(self.world,self.plan,self.budget,owner="owner")
        self.assertTrue(self.result.complete)

    def verify(self,result=None,plan_=None,budget=None,**kwargs):
        config=dict(owner="owner",expected_plan_digest=self.plan.digest)
        config.update(kwargs)
        return verify_path_plan(self.world,plan_ or self.plan,result or self.result,
                                budget or self.budget,**config)

    def test_exact_independent_complete_receipt_and_pooled_cap(self):
        v=self.verify(expected_receipt=self.result.receipt)
        self.assertTrue(v.ok)
        self.assertTrue(v.independently_closed)
        self.assertEqual(set(v.required_slots),
                         {("a","h"),("a","g"),("a","r"),("b","s"),("c","s")})
        self.assertEqual(v.active_paths,("law",))
        self.assertEqual(v.unresolved_slots,())
        self.assertEqual(v.reason,"verified_closed_plan")
        exact=self.verify(budget=replace(self.budget,max_work_units=v.work_units))
        self.assertTrue(exact.ok)
        for cap in range(v.work_units):
            short=self.verify(budget=replace(self.budget,max_work_units=cap))
            self.assertFalse(short.ok,(cap,short.reason))
            self.assertLessEqual(short.work_units,cap)

    def test_omitted_active_branch_cannot_claim_completion(self):
        # Existing current-view validator deliberately allows absent slots
        # in a local incomplete GraphView. Independent plan verifier detects
        # the omitted active nonfunctional branch.
        v=self.result.view
        evil=replace(v,edges=tuple(e for e in v.edges if e.id!="ce"),
                     slots=tuple(s for s in v.slots if (s.subject,s.predicate)!=("c","s")))
        self.assertTrue(verify_current_view(self.world,evil,self.budget,owner="owner").ok)
        result=replace(self.result,view=evil)
        refused=self.verify(result)
        self.assertFalse(refused.ok)
        self.assertEqual(refused.reason,"false_complete_omitted_path")
        self.assertEqual(refused.unresolved_slots,(("c","s"),))
        # Honest incomplete view remains a safe incomplete receipt.
        partial=self.verify(replace(result,complete=False,status="work_budget"))
        self.assertTrue(partial.ok)
        self.assertFalse(partial.independently_closed)

    def test_unauthorized_plan_even_if_forged_digest_matches_forged_result(self):
        changed=replace(self.plan,paths=())
        forged=extract_path_view(self.world,changed,self.budget,owner="owner")
        self.assertTrue(forged.complete)
        v=self.verify(forged,changed)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason,"unauthorized_plan_declaration")

    def test_stale_fit_pin_refuses_even_while_local_rows_current(self):
        bad=replace(self.plan,paths=(replace(self.plan.paths[0],
                                           fit_versions=(("ctx","old"),)),))
        result=extract_path_view(self.world,bad,self.budget,owner="owner")
        self.assertFalse(result.complete)
        v=self.verify(result,bad,expected_plan_digest=bad.digest)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason,"stale_law_pin")
        self.assertEqual(v.current_view.lookups,0)

    def test_forged_guard_activation_conflict_and_receipt(self):
        forged=replace(self.result,active_paths=(),inactive_paths=("law",))
        self.assertFalse(self.verify(forged).ok)
        forged=replace(self.result,conflict_slots=(("a","r"),))
        self.assertFalse(self.verify(forged).ok)
        forged=replace(self.result,cache_hits=self.result.cache_hits+1)
        self.assertFalse(self.verify(forged,expected_receipt=self.result.receipt).ok)

    def test_typed_head_target_mismatch_refused(self):
        world,_=sample()
        # r ends in Y, h expects Z; the generic extractor closes the
        # requested slot but it is not a qualified law-plan.
        p=plan(world,(PathSpec("wrong",("r",)),))
        result=extract_path_view(world,p,self.budget,owner="owner")
        v=verify_path_plan(world,p,result,self.budget,owner="owner",
                           expected_plan_digest=p.digest)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason,"head_target_mismatch")

    def test_unrequested_closed_slot_refused(self):
        # Add a perfectly current, reachable local observation not requested
        # by any path/guard/head. It cannot be smuggled into this receipt.
        from .extraction import EdgeRef,SlotEvidence
        extra=Fact("bg","ctx","b","g","d","6")
        self.world.records[extra.key]=extra
        self.world.index["ctx","b","g"]=(extra,)
        v=self.result.view
        e=EdgeRef(extra.key,"b","g","d","ctx","6",self.world.version,1,
                  "observation",True,self.world.scope_versions["ctx"])
        changed=replace(v,edges=v.edges+(e,),
                        slots=v.slots+(SlotEvidence("b","g",True,"observed",("bg",)),))
        self.assertTrue(verify_current_view(self.world,changed,self.budget,owner="owner").ok)
        r=self.verify(replace(self.result,view=changed))
        self.assertFalse(r.ok)
        self.assertEqual(r.reason,"unrequested_slot")

    def test_missing_guard_distinct_from_observed_inactive(self):
        p=replace(self.plan,paths=(replace(self.plan.paths[0],guard=("g","e")),))
        r=extract_path_view(self.world,p,self.budget,owner="owner")
        v=self.verify(r,p,expected_plan_digest=p.digest)
        self.assertTrue(v.ok)
        self.assertEqual(v.observed_inactive_paths,("law",))
        self.assertEqual(v.missing_guard_paths,())
        self.world.index["ctx","a","g"]=()
        r=extract_path_view(self.world,p,self.budget,owner="owner")
        v=self.verify(r,p,expected_plan_digest=p.digest)
        self.assertTrue(v.ok)
        self.assertEqual(v.missing_guard_paths,("law",))
        self.assertEqual(v.observed_inactive_paths,())
        self.assertEqual(v.inactive_paths,("law",))  # operational only

    def test_independent_state_count_cap_and_shared_prefix(self):
        p=replace(self.plan,paths=(self.plan.paths[0],
                                  PathSpec("L2",("r","s"),("g","d"))))
        result=extract_path_view(self.world,p,self.budget,owner="owner")
        self.assertTrue(result.complete)
        v=self.verify(result,p,expected_plan_digest=p.digest)
        self.assertTrue(v.ok)
        # Shared extractor is not used as the independent oracle; it may
        # need fewer product checks than the verifier.
        short=self.verify(result,p,expected_plan_digest=p.digest,
                          limits=PlanLimits(max_states=2))
        self.assertFalse(short.ok)
        self.assertEqual(short.reason,"verification_work_budget")


class ActualHKBPlanVerifyTests(unittest.TestCase):
    def test_expected_law_authority_and_revision(self):
        path=os.environ.get("GOA_HKB_ULTIMATE_CORE")
        if not path:
            self.skipTest("set GOA_HKB_ULTIMATE_CORE to pinned a262b357b/hkb/core.py")
        core=load_core(path)
        world,_=sample(core.Map,core.Role,core.Fact)
        world=world.revise(retract=("a-r-c",))
        law=core.Law("L",("r","s"),"h",("r","b"),
                     fit_versions=(("ctx",world.scope_versions["ctx"]),))
        p=plan(world,(PathSpec.from_hkb(law),))
        budget=ExtractionBudget(max_work_units=10000)
        result=extract_path_view(world,p,budget,owner="owner")
        before=world.dump()
        v=verify_path_plan(world,p,result,budget,owner="owner",
                           expected_plan_digest=p.digest,expected_laws=(law,),
                           expected_receipt=result.receipt)
        self.assertTrue(v.ok)
        self.assertTrue(v.independently_closed)
        self.assertEqual(world.dump(),before)
        forged=replace(law,key="different")
        v=verify_path_plan(world,p,result,budget,owner="owner",
                           expected_plan_digest=p.digest,expected_laws=(forged,))
        self.assertFalse(v.ok)
        self.assertEqual(v.reason,"law_declaration_mismatch")
        revised=world.revise(retract=("other",))
        v=verify_path_plan(revised,p,result,budget,owner="owner",expected_plan_digest=p.digest)
        self.assertFalse(v.ok)
        self.assertEqual(v.reason,"stale_plan_or_view")


if __name__=="__main__":
    unittest.main()
