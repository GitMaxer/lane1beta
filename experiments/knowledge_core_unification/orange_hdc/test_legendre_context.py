import unittest
import numpy as np
from legendre_context import LegendreContext,matrices,impulse_decoder

class LegendreTest(unittest.TestCase):
    def test_constant_and_explicit_gap(self):
        for d in (4,8,16,32):
            a=LegendreContext(d,128,3);b=LegendreContext(d,128,3)
            for x,n in (([1,2,-1],1),([0,0,0],17),([.5,-1,2],63),([0,0,0],1000)):
                for _ in range(n):a.step(x)
                b.advance_constant(x,n)
                np.testing.assert_allclose(a.state,b.state,atol=2e-13,rtol=2e-11)
                self.assertEqual(a.samples,b.samples)
            before=b.state.copy();count=b.samples
            with self.assertRaises(ValueError):b.advance_constant(None,100)
            np.testing.assert_array_equal(b.state,before);self.assertEqual(b.samples,count)
            with self.assertRaises(ValueError):b.observe(128)
    def test_stable_and_approximate(self):
        a,b=matrices(8,64)
        self.assertLess(max(abs(np.linalg.eigvals(a))),1)
        self.assertEqual(impulse_decoder(a,b,64,16).shape,(8,))
        h=LegendreContext(8,64,1)
        with self.assertRaises(ValueError):h.observe(0)
        h.advance_constant([1.],512)
        self.assertAlmostEqual(float(h.observe(20)[0]),1.,places=6)
