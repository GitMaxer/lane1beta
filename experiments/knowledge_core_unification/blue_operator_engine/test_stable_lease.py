import unittest
import numpy as np
from .work_budget import WorkBudget,BudgetExceeded
from .engine import KnowledgeFrame
from .query_session import StaleSession
class TestStableLease(unittest.TestCase):
    def setUp(self):
        from .test_operator_runtime import TestOperatorRuntime
        f=TestOperatorRuntime();f.setUp();self.f=f
    def test_exact_dynamic_g_and_delayed(self):
        f=self.f;l=f.runtime.begin_lease(f.owner,f.epoch,b'q',f.f,10,WorkBudget({'products':2048}),mode='fixed',fixed='pair',explore=True)
        for i,g in enumerate(([1.,0.],[.6,.4],[0.,1.],[1.,0.])):
            z=l.read(f.owner,f.epoch,b'q',f.f,g,10+i)
            np.testing.assert_array_equal(z.values,f.preps['pair'].read(f.f,g,trace=False).values)
        self.assertEqual(f.sel.summary()['counts']['pair'],0)
        l.finish(success=1.);self.assertEqual(f.sel.summary()['counts']['pair'],1)
        self.assertTrue(l.closed)
    def test_all_page_bound_refuses_and_revision(self):
        f=self.f
        with self.assertRaises(BudgetExceeded):f.runtime.begin_lease(f.owner,f.epoch,b'q',f.f,10,WorkBudget({'products':0}))
        l=f.runtime.begin_lease(f.owner,f.epoch,b'q',f.f,10,WorkBudget({'products':2048}),mode='fixed',fixed='pair',explore=True)
        l.read(f.owner,f.epoch,b'q',f.f,[1,0],10)
        f.models['pair'].revise(f.preps['pair'],1)
        with self.assertRaises(StaleSession):l.read(f.owner,f.epoch,b'q',f.f,[1,0],11)
        self.assertTrue(l.closed);self.assertEqual(f.sel.summary()['pending'],0)
    def test_registered_upper_bound_any_source(self):
        f=self.f
        q=f.runtime.full_support_quotes()
        self.assertIs(q,f.runtime.full_support_quotes())
        frame=KnowledgeFrame(np.zeros(64))
        l=f.runtime.begin_lease(f.owner,f.epoch,b'q',frame,10,WorkBudget({'products':2048}),mode='fixed',fixed='pair',full_support=True)
        a=l.read(f.owner,f.epoch,b'q',frame,[1,0],10)
        np.testing.assert_array_equal(a.values,f.preps['pair'].read(frame,[1,0],trace=False).values)
        l.close()
        f.models['pair'].revise(f.preps['pair'],1)
        self.assertIsNot(q,f.runtime.full_support_quotes())
if __name__=='__main__':unittest.main()
