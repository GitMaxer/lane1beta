import unittest
import numpy as np
from .controller import next_gap,increment
class TestController(unittest.TestCase):
    def test_bounds_and_empty(self):
        v=np.arange(128,dtype=np.float32);t=np.zeros(128,dtype=np.float32);r=np.ones(128,dtype=np.float32)
        self.assertEqual(next_gap(v,t,r),0.);r[:11]=0;self.assertEqual(next_gap(v,t,r),9.)
        self.assertEqual(increment([9.,-3.],True),[.25,-.25]);self.assertEqual(increment([9.,-3.],False),[0.,0.])
        self.assertEqual(increment([.2,-.4],True),[.05,-.1])
    def test_bad(self):
        with self.assertRaises(ValueError):increment([float('nan'),0.],True)
if __name__=='__main__':unittest.main()
