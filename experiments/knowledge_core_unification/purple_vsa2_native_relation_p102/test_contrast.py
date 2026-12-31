import unittest
import numpy as np
from .contrast import fit

class ContrastTests(unittest.TestCase):
    def test_exact_reflection_and_fixed_midpoints(self):
        rng=np.random.default_rng(42)
        mid=rng.normal(size=(30,7));mid[:,0]=0
        delta=rng.normal(size=(30,1)) * np.eye(7)[0]
        a,b=mid+delta,mid-delta
        op=fit(a,b,4)
        self.assertEqual(op.rank,1)
        np.testing.assert_allclose(op.apply(a),b,atol=1e-12)
        np.testing.assert_allclose(op.apply(mid),mid,atol=1e-12)
        np.testing.assert_allclose(op.apply(op.apply(a)),a,atol=1e-12)
    def test_no_positive_direction_never_forces_a_flip(self):
        a=np.arange(20).reshape(5,4).astype(float)
        op=fit(a,a,4)
        self.assertEqual(op.rank,0)
        np.testing.assert_array_equal(op.apply(a),a)
    def test_invalid_shape_and_nonfinite(self):
        with self.assertRaises(ValueError):fit([[1.,2.]],[[1.]],1)
        with self.assertRaises(ValueError):fit([[np.nan]],[[0.]],1)
        with self.assertRaises(ValueError):fit([[1.]],[[0.]],True)
        with self.assertRaises(ValueError):fit([[1.]],[[0.]],1).apply([1.,2.])
