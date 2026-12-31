import unittest
import numpy as np
from .local_sparse_pair_fit import fit_sparse_pairs
class TestSparsePairFit(unittest.TestCase):
    def test_fixed_slots_and_cal(self):
        g=np.random.default_rng(42);idx=g.permutation(16).reshape(8,2);w=g.choice((-1.,1.),size=(8,2))/np.sqrt(2.);X=g.normal(size=(6,2,16));C=g.normal(size=(4,2,16))
        for mode in ('paired','shuffled','unpaired'):
            q,info=fit_sparse_pairs(w,idx,X,C,mode=mode)
            np.testing.assert_allclose(np.linalg.norm(q,axis=1),np.linalg.norm(w,axis=1));self.assertTrue(all(v[2]>=v[1] for v in info))
        with self.assertRaises(ValueError):fit_sparse_pairs(w,idx,X[:,0],C)
