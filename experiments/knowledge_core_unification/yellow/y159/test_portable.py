import unittest
import numpy as np
from experiments.knowledge_core_unification.yellow.y159.calibration import block_top_two,build_source_bank,SourceObservation
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding
class TestPortable(unittest.TestCase):
 def test_cross_block_ties(self):
  W=np.array([[1.,3.,1.,3.,2.],[0.,0.,0.,0.,0.]],np.float32);X=np.array([[1.,0.],[-1.,0.]])
  for b in (1,2,3,7):
   w,m=block_top_two(W,X,b);np.testing.assert_array_equal(w,[1,0]);np.testing.assert_array_equal(m,[0.,0.])
 def test_unique_top(self):
  W=np.array([[1.,3.,1.,4.,2.]],np.float32);X=np.array([[1.]])
  for b in (1,2,7):
   w,m=block_top_two(W,X,b);np.testing.assert_array_equal(w,[3]);np.testing.assert_array_equal(m,[1.])
 def test_invalid_finite(self):
  with self.assertRaises(ValueError):block_top_two(np.array([[1.,np.nan]]),np.ones((1,1)),1)
 def test_typed_scope(self):
  W=np.zeros((516,3),np.float32)
  a=Binding(0,"s0","1"*64,"2"*64);b=Binding(1,"s1","3"*64,"4"*64);owner=object()
  v=np.zeros(516);v[0]=1
  bank,rows=build_source_bank(W,[SourceObservation(a,0,0,v,v),SourceObservation(b,0,1,v,v)],owner,"5"*64,(1,))
  self.assertEqual(len(rows),2);self.assertEqual(rows[0]["coefficients"],[0.,0.]);self.assertEqual(rows[0]["mode"],"fp32") # tie has no cert
  self.assertIsNone(bank.lookup(object(),"5"*64,(1,),a))
  self.assertIsNotNone(bank.lookup(owner,"5"*64,(1,),a))
  bank.close()
if __name__=="__main__":unittest.main()
