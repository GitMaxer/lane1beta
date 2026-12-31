import unittest
import numpy as np
from .conditional_residual_shrinkage import gain,blend
class TestShrinkage(unittest.TestCase):
    def test_exact_gain_and_bounded_update(self):
        m=np.ones((5,8));p=m+1;y=m+.25
        self.assertAlmostEqual(gain(m,p,y),.25)
        np.testing.assert_allclose(blend(m,p,.25),y)
        self.assertEqual(gain(m,p,m-1),0.)
        self.assertEqual(gain(m,p,p+1),1.)
        self.assertAlmostEqual(gain(m,m,y,prior=.4),.4)
        with self.assertRaises(ValueError):gain(m,p,y,ridge=-1)
