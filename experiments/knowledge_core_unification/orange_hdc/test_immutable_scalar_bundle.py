import unittest,numpy as np
from incremental_scalar_bundle import ScalarBundle
from immutable_scalar_bundle import ImmutableScalarBundle
class Immutable(unittest.TestCase):
    def test_exact_frozen_and_foreign(self):
        for mode in(False,True):
            a=ScalarBundle(('a','b'),516,256,1,(4,7),mode);b=ImmutableScalarBundle(('a','b'),516,256,1,(4,7),mode)
            self.assertEqual(a.config,b.config)
            with self.assertRaises(ValueError):b.masks.flags.writeable=True
            for i in range(1,20):
                v=(i*2,i*3);self.assertEqual(a.advance(i,v,a.pin),b.advance(i,v,b.pin));self.assertEqual(a.pin,b.pin)
            before=b.trace.copy();pin=b.pin;b.masks=b.masks.copy();b.masks.flags.writeable=False
            with self.assertRaises(ValueError):b.advance(20,(1,1),pin)
            np.testing.assert_array_equal(b.trace,before)
