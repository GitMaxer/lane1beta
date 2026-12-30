import unittest
import numpy as np
from block_orthogonal import BlockOrthogonal,BLOCKS,effective
class Orth(unittest.TestCase):
    def test_inverse_energy_gram(self):
        g=np.random.default_rng(42);x=g.normal(size=(8,516));q=BlockOrthogonal(7);m=g.choice([-1.,1.],516)
        y=q.forward(x);np.testing.assert_allclose(q.inverse(y),x,atol=2e-15,rtol=2e-14)
        z=q.involution(x,m);np.testing.assert_allclose(q.involution(z,m),x,atol=3e-15,rtol=3e-14)
        np.testing.assert_allclose(z@z.T,x@x.T,atol=2e-12,rtol=1e-12)
        for a,b in BLOCKS:np.testing.assert_allclose(np.sum(y[:,a:b]**2,axis=1),np.sum(x[:,a:b]**2,axis=1),atol=1e-12)
        self.assertAlmostEqual(effective(np.ones((1,516)))[0],516.)
