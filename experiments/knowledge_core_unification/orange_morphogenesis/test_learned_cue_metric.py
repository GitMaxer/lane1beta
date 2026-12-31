import unittest,numpy as np
from .learned_cue_metric import fit,transform,embed
class TestCueMetric(unittest.TestCase):
    def test_learned_geometry_psd_and_identity(self):
        r=np.random.default_rng(42);x=r.normal(size=(90,64));y=x[:,:3]
        center,eig,basis=fit(x,y,.1);p=transform(center,eig,basis,.5)
        self.assertEqual(p.shape,(64,64));self.assertGreaterEqual(np.linalg.eigvalsh(p).min(),.7)
        np.testing.assert_allclose(transform(center,eig,basis,0),np.eye(64),atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(embed(x,center,p),axis=1),1)
