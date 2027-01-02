import unittest,numpy as np
from joint_ball_bound import dual_bound,cap_constraints,threshold_limits
class JointBall(unittest.TestCase):
 def test_dual(self):
  self.assertTrue(dual_bound([[1.,0.]], [1.2])['excluded'])
  self.assertFalse(dual_bound([[1.,0.]],[.5])['excluded'])
  self.assertTrue(dual_bound([[1.,0.],[0.,1.]],[.8,.8])['excluded'])
 def test_cap(self):
  d=np.array([1.,-1.,0.,0.])/np.sqrt(2);base=np.ones(4)*2;Q=d[:,None]
  A,b=cap_constraints(base,1.,d,Q,np.zeros(4),np.ones(4)*8)
  self.assertFalse(dual_bound(A,b)['excluded'])
 def test_threshold(self):
  inv={'predict':lambda x:x-2.}
  lo,hi,bad=threshold_limits(inv,[1,-1,0])
  self.assertFalse(bad.any());self.assertLessEqual(lo[0],2.);self.assertGreaterEqual(hi[1],2.)
