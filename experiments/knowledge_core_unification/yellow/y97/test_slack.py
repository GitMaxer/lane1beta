import unittest
import numpy as np
from slack import interpolate
class TestSlack(unittest.TestCase):
 def test_exact_budget(self):
  x=np.array([-2.,1.]);z=np.array([0.,1.]);Q=np.eye(2);S=np.array([[.2,0],[.2,0.]])
  q,m=interpolate(x,z,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,np.array([.05,.05]),.25)
  self.assertAlmostEqual(m["actual_debt"],m["budget"],places=6)
  self.assertGreater(m["native_fraction"],.25)
  self.assertLessEqual(np.linalg.norm(q),np.linalg.norm(x))
 def test_no_debt(self):
  x=np.array([1.,1.]);z=np.zeros(2);Q=np.eye(2);S=np.array([[.2,0],[.2,0.]])
  q,m=interpolate(x,z,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,np.array([.05,.05]),0.)
  self.assertTrue(np.array_equal(q,x))
 def test_endpoint_and_reject(self):
  x=np.array([-2.,1.]);z=np.array([0.,1.]);Q=np.eye(2);S=np.array([[.2,0],[.2,0.]])
  a=(x,z,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,np.array([.05,.05]))
  self.assertTrue(np.array_equal(interpolate(*a,0.)[0],z))
  self.assertTrue(np.array_equal(interpolate(*a,1.)[0],x))
  with self.assertRaises(ValueError):interpolate(x,x,*a[2:],.25)
 def test_ignores_initial_negative(self):
  x=np.array([-2.,1.]);z=np.array([0.,1.]);Q=np.eye(2);S=np.array([[0,.2],[.2,0.]])
  q,m=interpolate(x,z,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,np.array([0.,.05]),0.)
  self.assertTrue(np.array_equal(q,x))
if __name__=="__main__":unittest.main()
