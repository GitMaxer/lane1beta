import unittest
import numpy as np
from legendre_context import matrices,exponentials
from affine_legendre_context import batch_steady,dc_decoder,steady

class DC(unittest.TestCase):
    def test_covariance(self):
        x=np.random.default_rng(42).standard_normal((300,4));offset=np.array([.5,20,1e3,-1e2])
        for fn in (matrices,exponentials):
            for d in (8,16):
                a,b=fn(d,32);m=batch_steady(x,a,b);n=batch_steady(x+offset,a,b)
                for lag in (1,8,24):
                    w=dc_decoder(a,b,32,lag)
                    self.assertAlmostEqual(float(w@steady(a,b)),1.,places=9)
                    z=np.einsum('tij,i->tj',n-m,w)
                    np.testing.assert_allclose(z,np.broadcast_to(offset,z.shape),rtol=1e-8,atol=1e-7)
