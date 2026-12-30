import unittest
import numpy as np
from support_gap_gate import upper
class Gate(unittest.TestCase):
 def test_exact_single_slab_upper(self):
  x=np.array([.8,.6]);A=np.array([[1.,0.]]);l=np.array([-.2]);u=np.array([.3]);y=np.array([.3,np.sqrt(.91)]);b,r=upper(A,l,u,x,y);self.assertGreaterEqual(b,x@y);self.assertLess(b-x@y,1e-7)
 def test_random_feasible_samples(self):
  r=np.random.default_rng(42)
  for _ in range(20):
   x=r.normal(size=8);x/=np.linalg.norm(x);A=r.normal(size=(4,8));A/=np.linalg.norm(A,axis=1,keepdims=True);l=np.full(4,-.2);u=np.full(4,.3);y=np.zeros(8);b,_=upper(A,l,u,x,y);q=r.normal(size=(4096,8));q/=np.maximum(1,np.linalg.norm(q,axis=1,keepdims=True));mask=((q@A.T>=l)&(q@A.T<=u)).all(axis=1);self.assertTrue(np.all(q[mask]@x<=b+1e-9))
