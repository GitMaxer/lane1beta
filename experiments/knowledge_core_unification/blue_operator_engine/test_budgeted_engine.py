import unittest
import numpy as np
from .budgeted_engine import *
from .engine import *
from .test_engine import fixture
from .selector import Plan
class TestBudgetedEngine(unittest.TestCase):
    def setUp(self):
        f,b,r=fixture()
        p0=ZonePage(Program('local',(),'object'),r.normal(size=(24,4)))
        p1=ZonePage(Program('dense',(Bind('object','relation','z','or','dense'),),'z'),r.normal(size=(32,4)))
        self.f=f;self.c={'local':Candidate(PreparedResonator(b,f,[p0]),[1]),'dense':Candidate(PreparedResonator(b,f,[p1]),[1])}
        self.s=OperatorSelector([Plan('local',1.),Plan('dense',1.)],seed=123)
    def test_mask_and_feedback(self):
        before=self.s.summary()
        a=route(self.s,self.f,self.c,WorkBudget({'products':100}),explore=True,mode='fixed',fixed='dense')
        self.assertEqual(a.choice.name,'local')
        self.assertEqual(a.eligible,('local',))
        self.assertEqual(a.resolution.costs.products,0)
        self.s.observe(a.choice,success=1,realized_cost=1.)
        self.assertEqual(self.s.summary()['counts']['local'],1)
        self.assertEqual(before['counts']['local'],0)
    def test_refusal_no_update(self):
        before=self.s.summary()
        with self.assertRaises(BudgetExceeded):route(self.s,self.f,self.c,WorkBudget({'memory_macs':0}),explore=True)
        self.assertEqual(before,self.s.summary())
        with self.assertRaises(ValueError):self.s.choose(self.f.h,allowed_plans=('absent',))
    def test_inference_immutable(self):
        before=self.s.summary()
        a=route(self.s,self.f,self.c,WorkBudget({'products':2048}),fixed='dense',mode='fixed')
        self.assertEqual(a.choice.name,'dense')
        self.assertIsNone(a.choice.token)
        self.assertEqual(before,self.s.summary())
if __name__=='__main__':unittest.main()
