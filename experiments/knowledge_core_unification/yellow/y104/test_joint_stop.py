import unittest
import numpy as np
from joint_stop import choose
from slab import margins
class TestJoint(unittest.TestCase):
 def test_joint_both_families(self):
  x=np.array([1.,1.]);z=np.array([.5,.5]);Q=np.array([[1.,0.]]);S=np.array([[.2,0.]])
  e=np.array([-.5,.5]);a=np.array([[0.,-1.]]);b=np.array([-.3])
  v,w,r=choose(x,z,Q,S,np.array([0]),e,1.,a,b)
  for q in (v,w):
   self.assertGreaterEqual(margins(S+np.outer(Q@q,e),np.array([0]))[0],.05-1e-8)
   self.assertGreaterEqual(float((a@q)[0]),-.3-1e-8)
   self.assertLessEqual(np.linalg.norm(q),np.linalg.norm(z)+1e-8)
 def test_unchanged_when_feasible(self):
  x=np.array([1.,1.]);z=x/2;Q=np.zeros((1,2));S=np.array([[.2,0.]])
  v,w,r=choose(x,z,Q,S,np.array([0]),np.array([-.5,.5]),1.,np.zeros((0,2)),np.zeros(0))
  self.assertTrue(np.allclose(v,z))
 def test_zero_and_bad_norm(self):
  x=np.array([1.,1.]);Q=np.zeros((1,2));S=np.array([[.2,0.]])
  args=(Q,S,np.array([0]),np.array([-.5,.5]),1.,np.zeros((0,2)),np.zeros(0))
  v,w,r=choose(x,np.zeros_like(x),*args);self.assertTrue(np.array_equal(v,np.zeros_like(x)))
  with self.assertRaises(ValueError):choose(x,2*x,*args)
if __name__=="__main__":unittest.main()
