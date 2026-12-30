import unittest
import numpy as np
from scalar import search,full_margin
class TestScalar(unittest.TestCase):
 def test_known_cap(self):
  S=np.array([[.2,0.],[0.,.2]]);B=np.array([[-.4,0.],[0.,.8]])
  r=search(S,B,np.array([0,1]))
  self.assertAlmostEqual(r["strict_cap"],.375,places=10)
  self.assertAlmostEqual(r["positive_cap"],.4975,places=10)
  self.assertGreaterEqual(r["choices"]["strict"]["margins"][0],.05-1e-10)
 def test_ties_and_random(self):
  rng=np.random.default_rng(42);S=rng.normal(size=(6,51));S[:,50]=S[:,0];B=rng.normal(size=S.shape);B[:,50]=B[:,0];y=np.arange(6)
  r=search(S,B,y);self.assertLessEqual(r["retained_lines"],r["total_lines"])
  for v in r["choices"].values():np.testing.assert_allclose(v["margins"],full_margin(S,B,y,v["alpha"]),atol=1e-10)
 def test_zero_cap_origin(self):
  r=search(np.array([[.03,0.]]),np.array([[-1.,0.]]),np.array([0]))
  self.assertEqual(r["strict_cap"],0.);self.assertEqual(r["choices"]["strict"]["alpha"],0.)
if __name__=="__main__":unittest.main()
