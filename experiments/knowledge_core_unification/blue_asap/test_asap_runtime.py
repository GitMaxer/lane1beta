import unittest
import numpy as np
try: from .asap_runtime import *
except ImportError: from asap_runtime import *

class Contracts(unittest.TestCase):
 def obs(self,receipt='r1',parent=None,depth=1,chem=None):return Observation('o','q',receipt,parent,depth,np.full(7,.5),np.array([.5,.5,.5,.8]) if chem is None else chem)
 def setUp(self):
  self.a=Operation.HKB_EXPAND;self.b=Operation.CA3_RULES
  self.ctrl=Controller.fit([Outcome(self.obs(),op,g,Cost(1,2),str(i%3)) for op,g in [(self.a,.8),(self.b,.3)] for i in range(18)])
  self.assertIsNone(self.ctrl.decide(self.obs(),{self.a:Cost(1,2)},Cost(2,2)).action)
  self.ctrl.calibrate([Outcome(self.obs(),op,g,Cost(1,2),'cal'+str(i%2)) for op,g in [(self.a,.8),(self.b,.3)] for i in range(12)])
 def test_no_truth_path_chem_price_only(self):
  o=self.obs();p=self.obs(chem=np.array([.9,.9,.1,.9]))
  self.assertEqual(self.ctrl.quality(o,self.a),self.ctrl.quality(p,self.a))
  self.assertNotEqual(self.ctrl.decide(o,{self.a:Cost(1,2)},Cost(1,2)).price,self.ctrl.decide(p,{self.a:Cost(1,2)},Cost(1,2)).price)
  self.assertFalse(o.diagnostics.flags.writeable)
 def test_selection_not_available(self):
  o=self.obs();self.assertEqual(self.ctrl.decide(o,{self.a:Cost(1,2),self.b:Cost(1,2)},Cost(2,2)).action,self.a)
  self.assertEqual(self.ctrl.decide(o,{Operation.FACT_CHECK:Cost(1,2)},Cost(2,2)).action,None)
  self.assertEqual(self.ctrl.decide(o,{self.a:Cost(1,3)},Cost(2,2)).action,None)
 def test_energy_and_stop(self):
  o=self.obs(chem=np.array([.9,.9,.1,.01]));self.assertIsNone(self.ctrl.decide(o,{self.a:Cost(1,2)},Cost(2,2)).action)
  self.assertIsNone(self.ctrl.decide(self.obs('r3','r2',3),{self.a:Cost(1,2)},Cost(2,2)).action)
 def test_chain(self):
  o=self.obs();chain=Chain(o,Cost(2,4));d=self.ctrl.decide(o,{self.a:Cost(1,2)},Cost(2,4));n=self.obs('r2','r1',2)
  with self.assertRaises(ValueError):chain.accept(d,self.obs('rx','bad',2),Cost(1,2))
  chain.accept(d,n,Cost(1,2));self.assertEqual((chain.ticks,chain.work),(1,2))
  with self.assertRaises(ValueError):chain.accept(d,n,Cost(1,2))
  with self.assertRaises(ValueError):chain.accept(d,self.obs('r3','r2',3),Cost(1,3))
 def test_cal_source_disjoint(self):
  with self.assertRaises(ValueError):self.ctrl.calibrate([Outcome(self.obs(),self.a,.2,Cost(1,2),'1')])
  q=self.ctrl.calibrate([Outcome(self.obs(),self.a,-.2,Cost(1,2),'other'+str(i%2)) for i in range(12)])
  self.assertEqual(q,frozenset());self.assertIsNone(self.ctrl.decide(self.obs(),{self.a:Cost(1,2)},Cost(2,2)).action)
 def test_min_support(self):
  c=Controller.fit([Outcome(self.obs(),self.a,.9,Cost(1,2),'one') for _ in range(20)])
  self.assertEqual(c.support,{})
if __name__=='__main__':unittest.main()
