"""Actual HKB frontier ordering safety, replay and downstream-label tests."""
import os
import unittest
from dataclasses import replace
from pathlib import Path

try:
    from .frontier_ordering import Candidate,Pair,SlotTable,calibrate,extract_ordered_view
    from .benchmark_frontier_ordering import (load_actual,make_case,run_ordered,run,quality,
        extraction,path_extraction,path_plan_verify,path_read)
except ImportError:
    from frontier_ordering import Candidate,Pair,SlotTable,calibrate,extract_ordered_view
    from benchmark_frontier_ordering import (load_actual,make_case,run_ordered,run,quality,
        extraction,path_extraction,path_plan_verify,path_read)


class TableTests(unittest.TestCase):
    def candidates(self):
        base=Candidate(("a","roleA"),False,True,3,0,1,4,0,100)
        alt=Candidate(("b","roleB"),True,True,1,-1,2,4,0,100)
        return base,alt

    def test_numeric_relative_keys_exclude_entity_and_role(self):
        b,a=self.candidates()
        self.assertEqual(a.relative(b),replace(a,key=("different","new")).relative(replace(b,key=("x","y"))))

    def test_group_support_and_calibration(self):
        b,a=self.candidates()
        rows=[Pair(f"fit{g}",a,b,1.,.8)for g in range(3)for _ in range(3)]
        table=SlotTable.fit(rows)
        self.assertTrue(table.active(False))
        self.assertTrue(table.active(True))
        cal=[Pair(f"cal{g}",a,b,1.,.8)for g in range(3)for _ in range(3)]
        self.assertTrue(calibrate(table,cal))
        cal.append(Pair("cal1",a,b,-1.,-.9))
        self.assertFalse(calibrate(table,cal))
        self.assertFalse(table.filtered(frozenset()).active(True))
        self.assertFalse(SlotTable.fit([Pair("one",a,b,1.,.8)]*100).active(False))


CORE=os.environ.get("GOA_HKB_CORE_PATH","")


@unittest.skipUnless(CORE and Path(CORE).is_file(),"pinned HKB U15 source not supplied")
class ActualFrontierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(CORE)

    def plan(self,c):
        return path_extraction.PathPlan(c.owner,c.world.version,"C",c.query.subject,c.query.predicate,
            tuple(path_extraction.PathSpec.from_hkb(l)for l in c.laws),c.world.scope_versions["C"])

    def test_lookup_targets_admitted_only_and_independent_closure(self):
        c=make_case(self.h,124001,1,"wide_reconvergence")
        plan=self.plan(c)
        class Spy:
            def __init__(self,w):self.w=w;self.reads=[]
            def __getattr__(self,key):return getattr(self.w,key)
            def lookup(self,scope,subject,predicate):
                self.reads.append((subject,predicate))
                return self.w.lookup(scope,subject,predicate)
        spy=Spy(c.world)
        result=extract_ordered_view(spy,plan,path_read._budget(4096),owner=c.owner,policy="structural")
        verified=path_plan_verify.verify_path_plan(c.world,plan,result.planned,path_read._budget(4096),owner=c.owner,
                     expected_plan_digest=plan.digest,expected_laws=c.laws)
        self.assertTrue(verified.ok and verified.independently_closed)
        self.assertEqual(set(spy.reads),set(verified.required_slots))
        self.assertEqual(len(spy.reads),len(set(spy.reads)))
        for t in result.trace:
            self.assertIn(t.chosen,{x.key for x in t.candidates})
        forged=replace(result.planned,view=replace(result.planned.view,slots=result.planned.view.slots[:-1]))
        self.assertFalse(path_plan_verify.verify_path_plan(c.world,plan,forged,path_read._budget(4096),owner=c.owner,
                     expected_plan_digest=plan.digest,expected_laws=c.laws).ok)

    def test_forced_unadmitted_target_never_reads_it(self):
        c=make_case(self.h,124003,0,"fork_conflict")
        plan=self.plan(c)
        result=extract_ordered_view(c.world,plan,path_read._budget(4096),owner=c.owner,policy="structural",
                                    forced_prefix=(("external0","external"),),forced_fee_index=0)
        self.assertFalse(result.forced_applied)
        self.assertFalse(result.planned.complete)
        self.assertIn("forced_unadmitted_target",result.planned.status)
        self.assertNotIn(("external0","external"),{(s.subject,s.predicate)for s in result.planned.view.slots})

    def test_budget_and_no_unsafe_terminal(self):
        for family in("fork_conflict","guard_conflict_mix","wide_reconvergence","shared_prefix_laws","repeated_role_cycles"):
            for cap in(128,256,512,1024,2048):
                c=replace(make_case(self.h,124013,1,family),cap=cap)
                for p in("structural","depth","breadth","random"):
                    o=run_ordered(c,p)
                    self.assertLessEqual(o.work,cap)
                    self.assertEqual(o.work,o.type_work+o.direct_work+o.path_work+o.verification_work+o.proof_work)
                    if o.status in{"fact","derived","unknown","refused"}:self.assertEqual(quality(c,o),1.)
                    if o.valid_hypothesis:self.assertEqual(o.status,"hypothesis")

    def test_counterfactual_replay_and_inactive_zero_fee(self):
        c=replace(make_case(self.h,124021,1,"branch_reconverge"),cap=2048)
        base=run_ordered(c,"structural")
        prefix=[];checked=False
        for t in base.trace:
            if len(t.candidates)>1:
                alt=t.candidates[1]
                replay=run_ordered(c,"structural",forced_prefix=tuple(prefix)+(alt.key,),forced_fee_index=len(prefix))
                self.assertEqual(tuple(x.chosen for x in replay.trace[:len(prefix)]),tuple(prefix))
                self.assertLessEqual(replay.work,c.cap)
                self.assertTrue(replay.forced_applied)
                checked=True;break
            prefix.append(t.chosen)
        self.assertTrue(checked)
        empty=SlotTable.fit([])
        learned=run_ordered(c,"safe_slot",empty,True)
        self.assertEqual((learned.status,learned.values,learned.work),(base.status,base.values,base.work))
        self.assertEqual(learned.feature_work,0)

    def test_full_cohort_gate_and_hypothesis_separation(self):
        r=run(self.h)
        self.assertEqual(r["protocol"]["held_queries"],108)
        self.assertGreater(r["FIT"]["actual_rollouts"],0)
        self.assertGreater(r["residual_CAL"]["actual_rollouts"],0)
        for split in("gate_controls","held_diagnostic"):
            for v in r[split].values():
                self.assertEqual(v["unsafe"],0)
                self.assertEqual(v["cap_violations"],0)
                self.assertLessEqual(v["expected_endpoint_hypothesis"],v["hypothesis_witness"])
                self.assertEqual(v["work"],sum(v[k]for k in("type_work","direct_work","path_work","verification_work","proof_work")))
            if not r["offline_safe_active"]:self.assertEqual(r[split]["safe_slot"]["feature_work"],0)


if __name__=="__main__":
    unittest.main()
