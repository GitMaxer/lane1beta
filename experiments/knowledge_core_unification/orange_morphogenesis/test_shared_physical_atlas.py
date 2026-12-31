import unittest,numpy as np
from .shared_physical_atlas import fit_atlas
class TestAtlas(unittest.TestCase):
    def test_lossless_shared_prefix(self):
        r=np.random.default_rng(122);b=r.normal(size=(4,64));x=r.normal(size=(30,4))@b
        a=fit_atlas(x,122,energy=.95)
        self.assertLessEqual(a.shared_rank,4);self.assertGreaterEqual(a.fit_energy,.95)
        z=r.normal(size=64);u=a.encode(z,'old');v=a.encode(z,'new')
        np.testing.assert_array_equal(u[:a.shared_rank],v[:a.shared_rank])
        np.testing.assert_allclose(a.inverse(u,'old'),z,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(u),np.linalg.norm(z),atol=1e-12)
        self.assertFalse(np.array_equal(u,v))
        t=a.distributed(z,'old');np.testing.assert_allclose(a.inverse_distributed(t,'old'),z,atol=1e-12)
        np.testing.assert_allclose(a.basis[:a.shared_rank]@t,a.basis[:a.shared_rank]@z,atol=1e-12)
        np.testing.assert_allclose(a.distributed(z),z,atol=1e-12)
        with self.assertRaises(ValueError):fit_atlas(np.zeros((2,64)),122)
