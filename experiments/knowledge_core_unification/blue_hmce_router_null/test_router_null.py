import unittest,math,numpy as np
from router_null import rotate,frame
class Tests(unittest.TestCase):
 def test_exact_budget_and_motor(self):
  for seed in range(10):
   g=np.random.default_rng(seed);R=g.normal(size=(4,64));q=g.normal(size=64).astype(np.float32);d=g.normal(size=64);a,r=rotate(q,d,R);b,s=rotate(q,d,R,sham=True);self.assertEqual(r['status'],s['status']);self.assertEqual(r['status'],'qualified');self.assertLess(abs(r['actual_angle']-s['actual_angle']),1e-6);self.assertGreater(np.linalg.norm(a-b),.1);self.assertTrue(np.allclose(R@a,R@q,atol=2e-6));self.assertTrue(np.allclose(R@np.roll(a,1),R@np.roll(q,1),atol=2e-6))
 def test_infeasible_and_degenerate_passthrough(self):
  q=np.zeros(64,dtype=np.float32);q[0]=1;R=np.eye(64);o,r=rotate(q,q,R);self.assertEqual(r['status'],'infeasible_fixed_angle');self.assertEqual(o.tobytes(),q.tobytes());R=np.zeros((4,64));o,r=rotate(q,q,R);self.assertEqual(r['status'],'source_tangent_degenerate');self.assertEqual(o.tobytes(),q.tobytes())
 def test_rank_deficient_and_signed_control(self):
  g=np.random.default_rng(99);R=np.repeat(g.normal(size=(1,64)),4,axis=0);q=g.normal(size=64).astype(np.float32);d=g.normal(size=64);o,r=rotate(q,d,R);self.assertEqual(r['rank'],2);self.assertEqual(r['status'],'qualified');self.assertTrue(np.allclose(R@o,R@q,atol=2e-6));self.assertLess(abs(np.linalg.norm(o)-np.linalg.norm(q)),2e-6)
 def test_invalid_nonfinite(self):
  with self.assertRaises(ValueError):rotate(np.ones(64),np.ones(64),np.zeros((4,64)))
  with self.assertRaises(ValueError):rotate(np.ones(64,dtype=np.float32),np.ones(64),np.full((4,64),np.nan))
if __name__=='__main__':unittest.main(verbosity=2)
