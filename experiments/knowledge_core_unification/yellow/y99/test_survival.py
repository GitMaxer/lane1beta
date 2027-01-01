import unittest
import numpy as np
from survival import choose
class TestSurvival(unittest.TestCase):
 def test_boundary(self):
  x=np.array([-2.,1.]);z=np.array([0.,1.]);Q=np.eye(2);S=np.array([[.2,0],[.2,0.]])
  q,m=choose(x,z,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,.01)
  self.assertAlmostEqual(m["native_fraction"],.095,places=6)
  self.assertGreater(q[0]+.2,.01)
 def test_no_danger(self):
  x=np.array([2.,1.]);z=np.array([0.,1.]);Q=np.eye(2);S=np.array([[.2,0],[.2,0.]])
  q,m=choose(x,z,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,.01)
  self.assertTrue(np.array_equal(q,x))
 def test_actual_rival_switch(self):
  x=np.array([2.]);z=np.array([0.]);Q=np.array([[1.]]);S=np.array([[.5,.4,0.]])
  q,m=choose(x,z,Q,S,np.array([0]),np.array([0.,-.1,1.]),1.,.01)
  self.assertAlmostEqual(m["native_fraction"],.245,places=6)
  with self.assertRaises(ValueError):choose(x,x,Q,S,np.array([0]),np.array([0.,-.1,1.]),1.,.01)
if __name__=="__main__":unittest.main()
