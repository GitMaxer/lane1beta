"""Numerical parity against the previous fit-only scalar ridge selector."""
import unittest
import numpy as np

from .benchmark_cross_space import select_fit_only_ridge
from .ridge_selection import scalar_select,select_batched


class RidgeTests(unittest.TestCase):
    def test_exact_choice_and_matrix_across_noise(self):
        for seed in range(10,30):
            rng=np.random.default_rng(seed)
            for n,d,q in ((9,2,2),(12,3,3),(18,4,2),(72,3,3)):
                x=rng.normal(size=(n,d))
                y=x@rng.normal(size=(d,q))+rng.normal(0,.1,(n,q))
                m,f=select_fit_only_ridge(x,y)
                a=select_batched(x,y)
                self.assertEqual(a.fraction,f)
                np.testing.assert_array_equal(a.matrix,m)
                _,_,scores=scalar_select(x,y)
                np.testing.assert_allclose(a.scores,scores,atol=1e-12,rtol=1e-12)

    def test_workspace_fallback_and_exact_tie(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(12,3)); y=np.ones((12,3))
        m,f=select_fit_only_ridge(x,y)
        a=select_batched(x,y)
        self.assertTrue(a.fallback)
        self.assertEqual(a.fraction,f)
        np.testing.assert_array_equal(a.matrix,m)
        y=rng.normal(size=(12,3))
        a=select_batched(x,y,max_workspace_bytes=0)
        self.assertTrue(a.fallback)
        np.testing.assert_array_equal(a.matrix,select_fit_only_ridge(x,y)[0])


if __name__=="__main__":
    unittest.main()
