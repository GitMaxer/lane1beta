import unittest
import numpy as np
from tools.probes.frontier_dynamic_trust_region import Anchor,OldRow,Panel,Readback,Policy,decide,MAX_DIM,MAX_ROWS,MAX_IDENTIFIER_CHARS
class AdmissionTests(unittest.TestCase):
 def setUp(self):self.anchor=Anchor(Panel((OldRow('x',0.,True),),'anchor'),(.1,))
 def run_probe(self,d,probe,**kw):return decide(self.anchor,d,probe=probe,origin='owner',new_receipt='credit',radius=kw.pop('radius',.1),**kw)
 def valid(self,x):return Readback(Panel((OldRow('x',0.,True),),'receipt'),'owner','credit',1.-float(x[0]),True,True)
 def test_no_writable_callback_argument(self):
  def probe(x):x.setflags(write=True);x[0]=min(x[0],.01);return self.valid(x)
  r=self.run_probe([.1],probe);self.assertEqual(r.status,'probe_failure');self.assertEqual(r.update,(0.,));self.assertFalse(r.accepted)
 def test_no_mutating_even_when_caught(self):
  def probe(x):
   with self.assertRaises(ValueError):x.setflags(write=True)
   self.assertIsInstance(x.base,bytes);return self.valid(x)
  self.assertTrue(self.run_probe([.1],probe).accepted)
 def test_proposal_shape_before_conversion(self):
  class SideEffect:
   def __float__(self):raise AssertionError('must not convert')
   def __array__(self,*a,**k):raise AssertionError('must not allocate')
  for d in ([SideEffect()]*(MAX_DIM+1),np.empty((MAX_DIM+1,),dtype=object),SideEffect(),[SideEffect()],np.empty((1,1))):
   with self.assertRaises(ValueError):self.run_probe(d,self.valid)
 def test_array_types_and_scalar_domain(self):
  for d in ([True],[10**1000],np.array([True]),np.array([1+1j]),[float('inf')]):
   with self.assertRaises(ValueError):self.run_probe(d,self.valid)
  self.assertTrue(self.run_probe(np.array([.1],dtype=np.float32),self.valid).accepted)
 def test_tolerances_shape_before_scalar(self):
  class Bad:
   def __float__(self):raise AssertionError('must not convert')
  for tol in ((Bad(),)*(MAX_ROWS+1),(True,),(10**1000,)):
   with self.assertRaises(ValueError):Anchor(self.anchor.panel,tol)
 def test_numeric_policy_radius_reject_bools(self):
  for kwargs in ({'min_radius':True},{'min_gain':True},{'max_radius':True}):
   with self.assertRaises(ValueError):Policy(**kwargs)
  with self.assertRaises(ValueError):self.run_probe([.1],self.valid,radius=True,policy=Policy(max_radius=2.))
 def test_identifier_bound(self):
  with self.assertRaises(ValueError):Anchor(Panel((OldRow('x'* (MAX_IDENTIFIER_CHARS+1),0.,True),),'anchor'),(.1,))
if __name__=='__main__':unittest.main()
