import unittest
import numpy as np
from .allocate import Allocator,words
class TestAllocator(unittest.TestCase):
    def test_immutable_tombstone(self):
        a=Allocator();first=a.admit(('s',1));a.admit(('s',2));np.testing.assert_array_equal(a.admit(('s',1)),first)
        self.assertEqual(int(first.sum()),16);self.assertEqual(words(first).shape,(4,));a.revoke(('s',1))
        with self.assertRaises(ValueError):a.admit(('s',1))
        self.assertEqual(a.size,2)
    def test_deterministic(self):
        a=Allocator();b=Allocator()
        for i in range(8):np.testing.assert_array_equal(a.admit(('role',i)),b.admit(('role',i)))
if __name__=='__main__':unittest.main()
