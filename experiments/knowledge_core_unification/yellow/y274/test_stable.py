import unittest
import numpy as np
from .stable import compile_maps

class TestStable(unittest.TestCase):
    def test_equal_energy_sign_reversal(self):
        F=np.eye(64)[:,:56];C=np.eye(64)[:,56:]
        J=np.zeros((2,8,2));J[:,0,0]=[5,-5];J[:,1,1]=[2,2]
        X=np.array([C[:,0],-C[:,0]])
        R,d=compile_maps(F,C,J,X)
        np.testing.assert_allclose(abs(R['amplitude']@C[:,0]),C[:,0],atol=1e-12)
        np.testing.assert_allclose(abs(R['stable']@C[:,0]),C[:,1],atol=1e-12)
        self.assertAlmostEqual(d['objectives']['stable']['variation'],0)
        self.assertGreater(d['objectives']['stable']['stable'],d['objectives']['amplitude']['stable'])
    def test_trace_extrema(self):
        r=np.random.default_rng(42);T=np.linalg.qr(r.normal(size=(64,64)))[0];F=T[:,:12];C=T[:,12:]
        J=r.normal(size=(4,52,32));X=r.normal(size=(20,64))
        _,d=compile_maps(F,C,J,X)
        a=np.array(d['code_eigenvalues']);b=np.array(d['stable_eigenvalues'])
        self.assertAlmostEqual(d['objectives']['stable']['stable'],float(a@b),places=11)
        self.assertAlmostEqual(d['objectives']['reverse']['stable'],float(a@b[::-1]),places=11)
        self.assertGreaterEqual(d['objectives']['amplitude']['amplitude']+1e-12,d['objectives']['stable']['amplitude'])
if __name__=='__main__':unittest.main()
