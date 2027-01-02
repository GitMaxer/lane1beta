import os
import unittest
from .benchmark_pipeline import load_actual
from .obligation_read import read_obligations

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class ObligationReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.h=load_actual(os.environ['GOA_HKB_CORE_PATH'])
    def fixture(self,kind):
        from .test_support_read import SupportReadTests
        x=SupportReadTests('test_support_matches_actual_hkb_and_no_fact_promotion');x.h=self.h
        return x.fixture(kind)
    def test_external_evidence_needs_not_facts(self):
        for kind,expected in (('supported','no_obligation'),('dependent','obligations'),('inferred','obligations'),('collision','revision_required')):
            w,l,q=self.fixture(kind);before=w.version
            out=read_obligations(w,owner='owner',context='C',query=q,laws=l,budget=4096)
            self.assertEqual(out.status,expected);self.assertEqual(w.version,before)
            self.assertFalse(out.write_permitted or out.execution_permitted)
            self.assertTrue(all(not p.write_permitted and not p.execution_permitted for p in out.proposal.obligations))
            if kind=='collision':self.assertTrue(all(p.object is None for p in out.proposal.obligations))
    def test_budget_and_no_auto_revision(self):
        w,l,q=self.fixture('inferred');before=w.version
        for cap in range(0,512,9):
            out=read_obligations(w,owner='owner',context='C',query=q,laws=l,budget=cap)
            self.assertLessEqual(out.work_units,cap)
            self.assertEqual(w.version,before)
            self.assertFalse(out.execution_permitted or out.write_permitted)

    def test_schedule_only_current_proposal(self):
        from .obligation_read import schedule_current_obligations
        w,l,q=self.fixture('inferred')
        out=read_obligations(w,owner='owner',context='C',query=q,laws=l,budget=4096)
        plan=schedule_current_obligations(w,out,owner='owner',observation_budget=1,work_budget=4096)
        self.assertLessEqual(plan.observation_cost,1)
        self.assertFalse(plan.execution_permitted or plan.write_permitted)
        self.assertTrue(plan.selected)
        new=w.revise(retract=('x',))
        with self.assertRaises(ValueError):
            schedule_current_obligations(new,out,owner='owner',observation_budget=1,work_budget=4096)
