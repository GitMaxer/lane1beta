import unittest
import numpy as np
from pair_geometry import make, axes, score, fit_predict, group_cov

class TestGeometry(unittest.TestCase):
    def test_partition_and_dimensions(self):
        x,i,j,r=make(7,'additive')
        z=x[i<64]
        self.assertEqual(axes(z,i[i<64],12).shape,(64,12))
        self.assertTrue(np.all(np.linalg.eigvalsh(group_cov(z,i[i<64])) >= -1e-10))
    def test_decode_independent_of_order(self):
        support=np.array([[0.,0.],[2.,2.],[.001,0.],[2.001,2.]])
        labels=np.array([7,9,7,9])
        query=np.array([[.2,.1],[1.9,1.8]])
        a=score(query,support,labels,np.array([7,9]))
        b=score(query,support[::-1],labels[::-1],np.array([7,9]))
        for aa,bb in zip(a,b): np.testing.assert_array_equal(aa,bb)
    def test_positive_and_negative_controls(self):
        a=fit_predict(2027,'additive')['models']
        b=fit_predict(2027,'nonlinear')['models']
        self.assertGreater(a['pair_identity']['novel_identity'],.95)
        self.assertLess(a['random']['novel_identity'],.1)
        self.assertLess(b['pair_identity']['novel_identity'],.5)
        self.assertGreater(a['pair_context']['known_context'],.98)
    def test_reproducibility(self):
        self.assertEqual(fit_predict(2039,'overlap'),fit_predict(2039,'overlap'))

if __name__=='__main__':unittest.main()
