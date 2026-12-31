import unittest
import numpy as np
from .local_rich_pair_contrast import fit_rich_pair_contrast
class TestPairContrast(unittest.TestCase):
    def test_pair_geometry(self):
        rng=np.random.default_rng(42);mask=np.arange(20)%2;w=np.zeros((2,20))
        for i in range(2):w[i,mask==i]=rng.normal(size=sum(mask==i))
        def groups(n):
            centers=rng.normal(size=(n,16));noise=rng.normal(size=(n,2,16))*.1
            return centers[:,None,:]+noise
        X,C=groups(8),groups(6)
        for mode in ('contrast','shuffled','unpaired'):
            z,info=fit_rich_pair_contrast(w,mask,4,X,C,mode=mode)
            self.assertTrue(np.array_equal(z[:,:4],w[:,:4]));np.testing.assert_allclose(np.linalg.norm(z[:,4:],axis=1),np.linalg.norm(w[:,4:],axis=1))
            self.assertTrue(np.all(z[np.arange(2)[:,None]!=mask[None,:]]==0));self.assertTrue(all(x['cal_after']>=x['cal_before'] for x in info))
        with self.assertRaises(ValueError):fit_rich_pair_contrast(w,mask,4,X.reshape(-1,16),C)
