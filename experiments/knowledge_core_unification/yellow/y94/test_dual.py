import unittest,numpy as np
from dual_trust import choose,dual_upper
class T(unittest.TestCase):
 def test_box_analytic(self):
  x=np.array([2.,1.]);X=np.array([[1.,0.]]);z,r=choose(x,X,[-np.inf],[.1]);v=.2+np.sqrt(4.99)
  self.assertLessEqual(r["lower"],v+1e-7);self.assertGreaterEqual(r["upper"],v-1e-7);self.assertLess(r["relative_gap"],1e-4)
 def test_no_constraint(self):
  x=np.array([1.,2.]);z,r=choose(x,np.empty((0,2)),[],[]);self.assertTrue(np.allclose(x,z));self.assertEqual(r["evaluations"],1)
 def test_no_motion(self):
  z,r=choose([1.,2.],np.eye(2),[0,0],[0,0]);self.assertTrue(np.allclose(z,0.));self.assertGreaterEqual(r["upper"],0.)
 def test_random_bound(self):
  rng=np.random.default_rng(42);x=rng.normal(size=3);R=np.linalg.norm(x);X=rng.normal(size=(4,3));lo=-rng.uniform(0,1,4);hi=rng.uniform(0,1,4);z,r=choose(x,X,lo,hi)
  for _ in range(1000):
   q=rng.normal(size=3);q*=R*rng.uniform()/np.linalg.norm(q)
   if np.all(X@q>=lo)and np.all(X@q<=hi):self.assertLessEqual(x@q,r["upper"]+1e-8)
if __name__=="__main__":unittest.main()
