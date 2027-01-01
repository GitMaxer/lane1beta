import unittest
import numpy as np
from incremental_scalar_bundle import ScalarBundle
class Bundle(unittest.TestCase):
    def test_exact_delta_and_stale_state(self):
        for m in(False,True):
            b=ScalarBundle(('a','b','c'),516,256,42,(0,9,100),m)
            g=np.random.default_rng(42)
            for i in range(1,60):
                new=tuple(map(int,g.integers(0,257,3)))
                b.advance(i,new,b.pin);np.testing.assert_array_equal(b.trace,b.recompute(new))
            with self.assertRaises(ValueError):b.advance(b.version+2,b.levels,b.pin)
            b.trace[0]+=1
            with self.assertRaises(ValueError):b.advance(b.version+1,b.levels,b.pin)
