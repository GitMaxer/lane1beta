import unittest
import numpy as np
from direction_credit import intervals,project,TOL
class DirectionTests(unittest.TestCase):
 def test_full_rival_interval(self):
  # Strongest competitor is not necessarily the most restrictive after the update.
  z=np.array([[.2,.1,.0,-.4]]);e=np.array([.2,.3,1.2,-.4]);lo,hi,f=intervals(z,[0],e,1.)
  self.assertAlmostEqual(f[0],.1);self.assertAlmostEqual(hi[0],TOL/.1);self.assertLessEqual(lo[0],0)
  for v in [0.,hi[0]]:self.assertGreaterEqual((z[0,0]+v*e[0] - (z[0,1:]+v*e[1:])).min(),.1-TOL-1e-12)
 def test_new_rival_bounds(self):
  z=np.array([[.2,.1,.095,-.4]]);e=np.array([.2,.2,1.2,-.4]);lo,hi,f=intervals(z,[0],e,1.)
  self.assertAlmostEqual(hi[0],.005+TOL);self.assertAlmostEqual(f[0],.1)
  self.assertLess((z[0,0]+.01*e[0]-(z[0,1:]+.01*e[1:])).min(),.1)
 def test_inactive_stock(self):
  x=np.array([2.,1.]);p,r=project(x,np.eye(2),np.array([-3.,-3.]),np.array([3.,3.]));np.testing.assert_equal(p,x);self.assertEqual(r['status'],'stock_feasible')
 def test_constrained_projection(self):
  x=np.array([2.,1.]);p,r=project(x,np.eye(2),np.array([-3.,-3.]),np.array([0.,3.]));np.testing.assert_allclose(p,[0.,1.],atol=1e-7);self.assertEqual(r['status'],'projected');self.assertLessEqual(np.linalg.norm(p),np.linalg.norm(x))
 def test_duplicate_opposite(self):
  x=np.array([1.,2.,3.]);A=np.array([[1.,0.,0.],[-1.,0.,0.]]);p,r=project(x,A,np.array([-np.inf,-np.inf]),np.array([0.,0.]));np.testing.assert_allclose(p,[0,2,3],atol=1e-7)
 def test_degenerate_conflict(self):
  z=np.array([[.4,.2,.1],[.2,.4,.1]]);lo,hi,f=intervals(z,[0,1],np.array([1.,-1.,0.]),1.);self.assertTrue(np.all(lo<=0) and np.all(hi>=0));p,r=project(np.array([1.,0.]),np.array([[1.,0.],[1.,0.]]),lo,hi);self.assertTrue(np.all(p[0]>=lo-1e-7) and np.all(p[0]<=hi+1e-7))
if __name__=='__main__':unittest.main()
