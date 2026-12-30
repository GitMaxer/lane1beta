import unittest,numpy as np
from trust import acquire
from slab import project
class Tests(unittest.TestCase):
 def test_bounded_acquisition(self):
  x=np.array([2.,1.]);X=np.array([[1.,0.]]);lo=[-np.inf];hi=[.1];z,r=acquire(x,X,lo,hi)
  self.assertLessEqual(z[0],.10000001);self.assertLessEqual(np.linalg.norm(z),np.linalg.norm(x)+1e-8);self.assertGreater(r["best_dot"],r["base_dot"]+1.);self.assertAlmostEqual(z[1],np.sqrt(4.99),places=4)
 def test_unchanged(self):
  x=np.array([2.,1.]);z,r=acquire(x,np.eye(2),[-10,-10],[10,10]);self.assertTrue(np.allclose(x,z))
 def test_no_feasible_motion(self):
  z,r=acquire([1.,2.],np.eye(2),[0,0],[0,0]);self.assertTrue(np.allclose(z,0.))
 def test_random(self):
  r=np.random.default_rng(180)
  for _ in range(8):
   X=r.normal(size=(8,5));x=r.normal(size=5);lo=-r.uniform(0,1,8);hi=r.uniform(0,1,8)
   z,m=acquire(x,X,lo,hi);self.assertTrue(np.all(X@z>=lo-1e-8)and np.all(X@z<=hi+1e-8));self.assertGreaterEqual(m["best_dot"],m["base_dot"]-1e-12)
if __name__=="__main__":unittest.main()
