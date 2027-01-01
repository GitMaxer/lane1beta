import unittest
import numpy as np
from balanced_identity_mask import design,evaluate
class Balanced(unittest.TestCase):
    def test_exact_sign_and_decreasing(self):
        g=np.random.default_rng(42);a=g.standard_normal((8,516));b=g.standard_normal((4,516));m=g.choice([-1.,1.],516)
        base,z,r=design(a,b,m,11)
        self.assertTrue(np.all(abs(z)==1));np.testing.assert_array_equal(b*z*z,b)
        self.assertLessEqual(r['greedy_loss'],r['bank_loss']);self.assertLessEqual(r['bank_loss'],r['fixed_loss'])
        self.assertLess(evaluate(a,b,z)['within_gram_error'],1e-12)
