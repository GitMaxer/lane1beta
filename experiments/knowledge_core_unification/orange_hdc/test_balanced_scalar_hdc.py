import unittest
import numpy as np
from balanced_scalar_hdc import ScalarPairCode
class Scalar(unittest.TestCase):
    def test_exact_balance_slope_and_packed(self):
        for d in(64,516,4096):
            for q in(16,256):
                t=ScalarPairCode(d,q,42);x=np.stack([t.encode(i)for i in range(q+1)]).astype(np.int32)
                self.assertTrue(np.all(x.sum(1)==0))
                for a,b in ((0,q),(q//2,q//2+1),(q-1,2),(4,1)):
                    self.assertAlmostEqual(float(x[a]@x[b])/d,t.exact_cos(a,b))
                    np.testing.assert_array_equal(t.transition(t.packed(a),a,b),t.packed(b))
                bad=t.packed(0).copy();bad[0]^=1
                with self.assertRaises(ValueError):t.transition(bad,0,q)
