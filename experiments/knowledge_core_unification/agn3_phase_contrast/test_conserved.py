import unittest
import numpy as np
from conserved_readout import redistribute
class ConservedTests(unittest.TestCase):
 def test_conservation_and_same_angle(self):
    n=0
    for seed in range(64):
        r=np.random.default_rng(seed);g=(6.8+r.normal(size=32)*.15).astype(np.float32);d=r.normal(size=32);s=r.normal(size=32);a,t=redistribute(g,d,s);b,u=redistribute(g,d,s,sham=True);self.assertEqual(t,u);n+=t>0
        for x in (a,b):
            self.assertTrue(np.all((x>=0)&(x<=8)));self.assertAlmostEqual(float(np.sum(x.astype(float))),float(np.sum(g.astype(float))),places=5);np.testing.assert_allclose(np.sum(x.astype(float)**2),np.sum(g.astype(float)**2),rtol=2e-7)
        np.testing.assert_allclose(np.linalg.norm(a.astype(float)-g),np.linalg.norm(b.astype(float)-g),atol=2e-6)
        self.assertGreaterEqual(float((a-g)@d)+1e-6,0.)
    self.assertGreater(n,50)
 def test_abstain(self):
    g=np.ones(32,np.float32);d=np.arange(32);s=np.cos(d);a,t=redistribute(g,d,s);self.assertEqual(t,0.);np.testing.assert_array_equal(a,g)
    g=np.linspace(0,8,32,dtype=np.float32);a,t=redistribute(g,np.ones(32),s);self.assertEqual(t,0.);np.testing.assert_array_equal(a,g)
    with self.assertRaises(ValueError):redistribute(g,d,s,angle=1.)
if __name__=='__main__':unittest.main()
