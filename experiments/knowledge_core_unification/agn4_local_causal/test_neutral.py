import unittest
import numpy as np
from neutral_rotation import candidates
class NeutralTests(unittest.TestCase):
 def test_constraints(self):
    n=0
    for seed in range(256):
        r=np.random.default_rng(seed);g=(6.8+r.normal(size=32)*.12).astype(np.float32);d=r.normal(size=32);w=np.exp(r.normal(size=32));s=r.normal(size=32);a,b,t,why=candidates(g,d,w,s);n+=t>0
        for y in (a,b):
            self.assertTrue(np.all((y>=0)&(y<=8)));np.testing.assert_allclose(y.astype(float).sum(),g.astype(float).sum(),atol=5e-6,rtol=0);np.testing.assert_allclose(np.linalg.norm(y.astype(float)),np.linalg.norm(g.astype(float)),atol=1e-6,rtol=0);self.assertLess(abs(float(w@(y.astype(float)-g.astype(float)))),2e-5)
        self.assertAlmostEqual(float(np.linalg.norm(a.astype(float)-g)),float(np.linalg.norm(b.astype(float)-g)),places=5)
    self.assertGreater(n,200)
 def test_abstain(self):
    z=np.full(32,6.8,np.float32);d=np.arange(32);a,b,t,_=candidates(z,d,d,np.sin(d));self.assertEqual(t,0.);np.testing.assert_array_equal(a,z);np.testing.assert_array_equal(b,z)
if __name__=='__main__':unittest.main()
