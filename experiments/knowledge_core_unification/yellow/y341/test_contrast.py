import unittest
import numpy as np
from .contrast import enhance
class TestContrast(unittest.TestCase):
    def test_invariant_and_contrast(self):
        for a in (np.zeros(128,dtype=np.float32),np.full(128,7.,dtype=np.float32)):np.testing.assert_array_equal(enhance(a),a)
        a=np.full(128,7.,dtype=np.float32);a[:8]+=.7
        b=enhance(a);self.assertAlmostEqual(float(b.astype(float).sum()),float(a.astype(float).sum()),places=3);self.assertGreater(float(b[0]-b[-1]),float(a[0]-a[-1]))
        self.assertTrue(np.all(b>=0));self.assertLessEqual(b.max(),4*a.max())
    def test_bad(self):
        with self.assertRaises(ValueError):enhance(-np.ones(128))
if __name__=='__main__':unittest.main()
