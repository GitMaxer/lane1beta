import os
import unittest
from dataclasses import replace
from .benchmark_pipeline import load_actual
from .test_fact_compatibility import fixture
from .extraction import GraphRequest
from .cognitive_menu import GraphIntent,dispatch
from .hypothesis_gaps import explain_hypothesis

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class TestHypothesisGaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])
    def setup_fixture(self):
        w=fixture(self.h);q=GraphRequest('owner',w.version,'C',('born_in','in_region','likes'),2,subjects=('p',),expected_scope_version=w.scope_versions['C']);intent=GraphIntent(q,'kplex_hypothesis','pruned');r=dispatch(w,intent,budget=100000)
        self.assertEqual(r.status,'hypothesis');return w,intent,r
    def test_exact_unknown_pairs(self):
        w,i,r=self.setup_fixture();g=explain_hypothesis(w,i,r,budget=4096)
        self.assertEqual(g.status,'hypothesis_gap_complete');self.assertFalse(g.execution_permitted)
        self.assertEqual({tuple(sorted((x.left.id,x.right.id))) for x in g.gaps},{tuple(sorted(p)) for p in r.result.search.missing_pairs})
        self.assertTrue(all(x.status=='unknown_local_compatibility' for x in g.gaps))
        self.assertTrue(all(x.left.version==w.version and x.right.version==w.version for x in g.gaps))
    def test_tamper_missing_pair_and_stale(self):
        w,i,r=self.setup_fixture();forged=replace(r,result=replace(r.result,search=replace(r.result.search,missing_pairs=())))
        self.assertTrue(r.result.search.missing_pairs)
        self.assertEqual(explain_hypothesis(w,i,forged,budget=4096).reason,'gap_receipt_mismatch')
        stale=w.revise(retract=('c',))
        self.assertEqual(explain_hypothesis(stale,i,r,budget=4096).status,'refused')
    def test_budget_and_no_partial_goal(self):
        w,i,r=self.setup_fixture();full=explain_hypothesis(w,i,r,budget=4096)
        for cap in range(0,full.work_units):
            x=explain_hypothesis(w,i,r,budget=cap)
            self.assertLessEqual(x.work_units,cap)
            self.assertNotEqual(x.status,'hypothesis_gap_complete')
            self.assertEqual(x.gaps,())
