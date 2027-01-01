import unittest
import numpy as np
from stateless_scalar_hdc import StatelessScalarCode,ScalarState
class Stateless(unittest.TestCase):
    def test_exact_bijection_balance_state(self):
        for d in(64,516,4096):
            x=StatelessScalarCode(d,256,42);self.assertEqual(len(set(x.permute(np.arange(d)))),d)
            s=ScalarState(x,0)
            for i,k in enumerate((1,10,256,30,31,0,45),1):
                np.testing.assert_array_equal(s.advance(i,k,s.pin),x.packed(k));self.assertEqual(int(x.encode(k).sum()),0)
            with self.assertRaises(ValueError):s.advance(s.revision,1,s.pin)
            previous=s.pin;s.advance(s.revision+1,s.level,s.pin);self.assertNotEqual(previous,s.pin)
            with self.assertRaises(ValueError):s.advance(s.revision+1,1,previous)
            s.packed[0]^=1
            with self.assertRaises(ValueError):s.advance(s.revision+1,1,s.pin)
