import unittest,numpy as np
from geometry_sensitivity import solve_geometry
class GeometryTests(unittest.TestCase):
 def test_two_independent_rows(self):
  x=np.eye(2);ys=[0,1];l=np.zeros((2,4));o=np.zeros(2)
  r,d=solve_geometry(x,ys,l,o,[0,1]);self.assertEqual(r['status'],'solved')
  p=x@d;self.assertTrue(all(p[i,ys[i]]-max([p[i,j] for j in range(4) if j!=ys[i]]+[0])>=.1-1e-8 for i in range(2)))
 def test_identical_conflicting_targets(self):
  x=np.ones((2,1));ys=[0,1];l=np.zeros((2,4));o=np.zeros(2)
  r,d=solve_geometry(x,ys,l,o,[0,1]);self.assertEqual(r['status'],'linear_infeasible');self.assertIsNone(d)
 def test_outside_max(self):
  x=np.ones((1,1));ys=[0];l=np.zeros((1,4));o=np.array([.5])
  r,d=solve_geometry(x,ys,l,o,[0]);self.assertEqual(r['status'],'solved');self.assertAlmostEqual(float(d[0,0]),.6,places=7)
 def test_already_safe(self):
  x=np.ones((1,1));ys=[0];l=np.array([[.3,0.,0.,0.]]);o=np.array([.1])
  r,d=solve_geometry(x,ys,l,o,[0]);self.assertEqual(r['status'],'solved');self.assertLess(r['delta_norm'],1e-8)
if __name__=='__main__':unittest.main()
