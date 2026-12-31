import unittest
import numpy as np
from .chart import fit,apply
class TestChart(unittest.TestCase):
    def test_mean_shift(self):
        rng=np.random.default_rng(42);B=rng.normal(size=(8,256));A=B+np.arange(256)*.001
        chart=fit(A,B,'mean');x=B[0];y=A[0]/np.linalg.norm(A[0])
        np.testing.assert_allclose(apply(x,chart),y,atol=1e-14)
        np.testing.assert_allclose(apply(x,fit(A,B)),y,atol=1e-14)
    def test_shape(self):
        with self.assertRaises(ValueError):fit(np.zeros((7,256)),np.zeros((7,256)))
if __name__=='__main__':unittest.main()
