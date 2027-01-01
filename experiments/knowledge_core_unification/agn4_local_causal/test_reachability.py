import unittest,numpy as np
from reachability import coordinate_envelope
from conserved_readout import redistribute
class EnvelopeTests(unittest.TestCase):
 def test_random_rotations_inside_bound(self):
    for seed in range(128):
        r=np.random.default_rng(seed);g=(6.8+r.normal(size=32)*.15).astype(np.float32);lo,hi=coordinate_envelope(g,.6)
        for _ in range(8):
            a,t=redistribute(g,r.normal(size=32),r.normal(size=32),angle=.6)
            self.assertTrue(np.all(a>=lo-1e-6));self.assertTrue(np.all(a<=hi+1e-6))
 def test_tight_unclipped_coordinate(self):
    g=np.linspace(6.6,7.2,32);lo,hi=coordinate_envelope(g,.35);x=g-g.mean();rho=np.linalg.norm(x);u=x/rho;idx=9;e=np.eye(len(g))[idx]-1/len(g);v=e-u*(u@e);v/=np.linalg.norm(v)
    y=g.mean()+rho*(np.cos(.35)*u+np.sin(.35)*v);self.assertAlmostEqual(y[idx],hi[idx],places=10)
if __name__=='__main__':unittest.main()
