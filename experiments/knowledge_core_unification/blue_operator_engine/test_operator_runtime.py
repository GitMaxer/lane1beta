import unittest
import numpy as np
from .operator_runtime import *
from .engine import *
from .prepared import *
from .selector import Plan,OperatorSelector
from .tensor_sketch import TensorSketch

class TestOperatorRuntime(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.f=KnowledgeFrame(r.normal(size=64))
        b=OperatorBank({}, {'pair':TensorSketch.create(24,24,32,1)})
        a=ZonePage(Program('raw',(),'object'),r.normal(size=(24,3)))
        c=ZonePage(Program('bind',(Bind('object','relation','z','pair','dense'),),'z'),r.normal(size=(32,3)))
        self.preps={'local':PreparedResonator(b,self.f,[a,c]),'pair':PreparedResonator(b,self.f,[c,a])}
        self.models={k:PreparedModelHandle(v)for k,v in self.preps.items()}
        self.sel=OperatorSelector([Plan('local',1),Plan('pair',2)],seed=2)
        self.runtime=AdaptiveOperatorRuntime(self.models,self.sel);self.owner=object();self.epoch=object()
    def start(self,**kw):
        return self.runtime.begin(self.owner,self.epoch,b'q',self.f,10,**kw)
    def read(self,s,t,gates,cap=2048):
        return s.read(self.owner,self.epoch,b'q',self.f,gates,t,WorkBudget({'products':cap}))
    def test_sequence_cache_exact_delayed_feedback(self):
        s=self.start(explore=True,mode='fixed',fixed='pair',cache_bytes=96)
        gs=[{'local':[1,0],'pair':[1,0]},{'local':[1,0],'pair':[.5,.5]},{'local':[1,0],'pair':[1,0]}]
        for i,g in enumerate(gs):
            a=self.read(s,10+i,g)
            np.testing.assert_array_equal(a.resolution.values,self.preps['pair'].read(self.f,g['pair'],trace=False).values)
            self.assertEqual(a.choice.name,'pair')
            self.assertFalse(a.execution_permitted)
        self.assertEqual(self.sel.summary()['counts']['pair'],0)
        self.assertTrue(a.resolution.reused_pages)
        s.finish(success=1)
        self.assertEqual(self.sel.summary()['counts']['pair'],1)
        self.assertTrue(s.closed)
    def test_budget_change_abandons_sequence(self):
        s=self.start(explore=True,mode='fixed',fixed='pair')
        self.read(s,10,{'local':[1,0],'pair':[0,1]},cap=0)
        with self.assertRaises(BudgetExceeded):self.read(s,11,{'local':[1,0],'pair':[1,0]},cap=0)
        self.assertTrue(s.closed)
        self.assertEqual(self.sel.summary()['pending'],0)
        self.assertEqual(self.sel.summary()['counts']['pair'],0)
    def test_revision_and_owner_guard(self):
        s=self.start()
        self.read(s,10,{'local':[1,0],'pair':[1,0]})
        self.models['pair'].revise(self.preps['pair'],1)
        with self.assertRaises(StaleSession):self.read(s,11,{'local':[1,0],'pair':[1,0]})
        s=self.start()
        with self.assertRaises(StaleSession):s.read(object(),self.epoch,b'q',self.f,{'local':[1,0],'pair':[1,0]},10,WorkBudget({'products':2048}))
    def test_volatile_observation_receipt(self):
        s=self.start(policy='volatile',explore=True,mode='fixed',fixed='local')
        a=self.read(s,10,{'local':[1,0],'pair':[1,0]},cap=0)
        with self.assertRaises(RuntimeError):self.read(s,11,{'local':[1,0],'pair':[1,0]},cap=0)
        s.observe_read(a,success=.5)
        b=self.read(s,11,{'local':[1,0],'pair':[1,0]},cap=0)
        self.assertTrue(b.resolution.reused_pages)
        s.finish()
        self.assertEqual(self.sel.summary()['counts']['local'],1)
        self.assertEqual(self.sel.summary()['pending'],0)
    def test_nan_and_abandon_no_reward(self):
        s=self.start(policy='volatile',explore=True,mode='fixed',fixed='local')
        with self.assertRaises(ValueError):s.read(self.owner,self.epoch,b'q',self.f,{'local':[1,0],'pair':[1,0]},10,WorkBudget({'products':2048}),scalar_budget=float('nan'))
        a=self.read(s,10,{'local':[1,0],'pair':[1,0]},cap=0)
        s.abandon_read(a)
        self.assertEqual(self.sel.summary()['pending'],0)
        b=self.read(s,11,{'local':[1,0],'pair':[1,0]},cap=0)
        self.assertTrue(b.resolution.reused_pages)
        s.close();self.assertEqual(self.sel.summary()['counts']['local'],0)
if __name__=='__main__':unittest.main()
