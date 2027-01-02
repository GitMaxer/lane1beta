"""Pairwise switch and actual distinct operator qualification tests."""
import os
import unittest
from dataclasses import replace
from pathlib import Path

try:
    from .pairwise_routing import ContextKey, PairFeedback, SwitchTable, calibrate_safe_switches
    from .benchmark_distinct_routing import load_actual, make_case, common, context, operate, run, STATIC, LEARNED, BASIC, quality, router_fee
except ImportError:
    from pairwise_routing import ContextKey, PairFeedback, SwitchTable, calibrate_safe_switches
    from benchmark_distinct_routing import load_actual, make_case, common, context, operate, run, STATIC, LEARNED, BASIC, quality, router_fee


def key():
    return ContextKey(2,1,3,True,6,0,1,20,512,True)


class PairTests(unittest.TestCase):
    def records(self,prefix,delta=.1,utility=.08):
        return [PairFeedback(f"{prefix}{g}",key(),"alternative",delta,utility)for g in range(3)for _ in range(3)]

    def test_group_supported_switch_and_calibration(self):
        table=SwitchTable.fit("anchor",self.records("fit"))
        self.assertTrue(table.has_switches(False))
        self.assertTrue(table.has_switches(True))
        d=table.choose(key(),robust=True)
        self.assertEqual(d.policy,"alternative")
        self.assertLessEqual(d.lookups,3)
        allowed=calibrate_safe_switches(table,self.records("cal"),min_switches=4,min_groups=2)
        self.assertEqual(allowed,frozenset({"alternative"}))
        self.assertTrue(table.filtered_safe(allowed).has_switches(True))

    def test_regression_veto_and_empty_offline_disable(self):
        rows=self.records("fit",delta=.1,utility=.08)
        rows.append(PairFeedback("fit1",key(),"alternative",-1.,-.9))
        table=SwitchTable.fit("anchor",rows)
        self.assertFalse(table.has_switches(True))
        self.assertEqual(table.choose(key(),robust=True).policy,"anchor")
        empty=SwitchTable.fit("anchor",self.records("fit",delta=0.,utility=-.01))
        self.assertFalse(empty.has_switches(False))
        self.assertEqual(empty.choose(key(),robust=False).policy,"anchor")
        self.assertGreater(empty.supported_pairs,0)

    def test_calibration_rejects_proposed_loss(self):
        table=SwitchTable.fit("anchor",self.records("fit"))
        cal=self.records("cal")
        cal.append(PairFeedback("cal1",key(),"alternative",-1.,-.9))
        allowed=calibrate_safe_switches(table,cal,min_switches=4,min_groups=2)
        self.assertFalse(allowed)
        self.assertFalse(table.filtered_safe(allowed).has_switches(True))

    def test_group_count_not_row_count(self):
        rows=[PairFeedback("one",key(),"alternative",1.,.8)]*100
        table=SwitchTable.fit("anchor",rows)
        self.assertEqual(table.supported_pairs,0)
        self.assertFalse(table.has_switches(False))


CORE=os.environ.get("GOA_HKB_CORE_PATH","")


@unittest.skipUnless(CORE and Path(CORE).is_file(),"pinned HKB U15 core not supplied")
class ActualDistinctTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=load_actual(CORE)

    def test_context_does_not_read_world_or_expected(self):
        c=make_case(self.h,84001,0,"guard_inactive_dense")
        s,v,out=common(c)
        k=context(c,s,c.budget-out.work)
        self.assertEqual(k,context(replace(c,world=None,expected=("wrong",("label",))),s,c.budget-out.work))
        self.assertGreater(router_fee(c),0)

    def test_all_distinct_arms_hard_cap_and_oracle(self):
        config={"path":(1,3),"minimal":(1,4),"guard":(.8,.25),"recurrent":(8,)}
        for family in ("typed_chain","guard_inactive_dense","guard_conflict_dense","repeat_role_cycle",
                       "heterogeneous_fanout","law_collision","source_replica","scope_noise_stale","reconvergence"):
            c=make_case(self.h,84007,1,family)
            s,v,out=common(c)
            for mode in BASIC:
                for cap in (9,128,256,512,1024,2048):
                    a=operate(c,v,mode,cap,config)
                    self.assertLessEqual(a.work,cap)
                    if a.terminal:self.assertEqual(quality(c,a),1.)

    def test_full_cohort_paired_caps_and_gate(self):
        r=run(self.h)
        self.assertEqual(r["protocol"]["gate_queries"],108)
        self.assertEqual(r["protocol"]["held_queries"],120)
        self.assertEqual(set(r["gate"]),set(LEARNED))
        for split in ("gate_controls","held_diagnostic"):
            rows=r[split].values()
            self.assertEqual(len({x["direct_work"]for x in rows}),1)
            for report in rows:
                self.assertEqual(report["unsafe"],0)
                self.assertEqual(report["cap_violations"],0)
                self.assertEqual(report["direct_nonfast"],0)
        if not any(a["admitted"]for a in r["gate"].values()):
            self.assertIn(r["selected_policy"],STATIC)


if __name__=="__main__":
    unittest.main()
