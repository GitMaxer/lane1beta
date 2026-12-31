import unittest,numpy as np
from .latent_physical_domains import distances
class TestBoundedDistance(unittest.TestCase):
    def test_exact_dtype_and_ties(self):
        r=np.random.default_rng(42)
        for dtype in (np.float32,np.float64):
            x=r.normal(size=(130,256)).astype(dtype);c=r.normal(size=(97,256)).astype(dtype);c[1]=c[0]
            direct=np.sum((x[:,None,:]-c[None,:,:])**2,axis=2);v=distances(x,c)
            self.assertEqual(v.dtype,direct.dtype);np.testing.assert_array_equal(v,direct);np.testing.assert_array_equal(v.argmin(1),direct.argmin(1))
