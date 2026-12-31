import unittest,numpy as np
from .local_rich_covariance import fit_rich_covariance
class TestLocalRichCovariance(unittest.TestCase):
    def test_equal_norm_stock_and_cal(self):
        rng=np.random.default_rng(328);m=np.arange(80)%4;a=rng.normal(size=(4,80));a*=np.arange(4)[:,None]==m;X=rng.normal(size=(20,64));C=rng.normal(size=(10,64));
        for mode in ('principal','permuted','diverse'):
            z,info=fit_rich_covariance(a,m,16,X,C,mode=mode);np.testing.assert_array_equal(z[:,:16],a[:,:16]);np.testing.assert_allclose(np.linalg.norm(z[:,16:],axis=1),np.linalg.norm(a[:,16:],axis=1),atol=1e-12);self.assertTrue(all(v['cal_after']>=v['cal_before']-1e-12 for v in info));self.assertTrue(np.all(z[np.arange(4)[:,None]!=m]==0))
        with self.assertRaises(ValueError):fit_rich_covariance(a+1,m,16,X,C)
