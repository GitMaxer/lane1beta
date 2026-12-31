import unittest
import numpy as np
from .geometry import feature
class TestGeometry(unittest.TestCase):
    def test_exact_current_and_count(self):
        a=np.zeros(128);s=np.full(128,-1);a[:4]=[1,2,5,4];s[:4]=[0,1,-2,-2]
        x=feature(a,s,'current');y=feature(a,s,'magnitude');z=feature(a,s,'raw')
        self.assertEqual(np.count_nonzero(x),2);self.assertEqual(np.count_nonzero(y),2);self.assertEqual(np.count_nonzero(z),4)
        np.testing.assert_array_equal(np.flatnonzero(x),[0,1]);np.testing.assert_array_equal(np.flatnonzero(y),[2,3])
        self.assertAlmostEqual(np.linalg.norm(x),1.)
    def test_refuse_carry_and_bad_geometry(self):
        a=np.zeros(128);s=np.full(128,-1);a[1]=1;s[1]=-2
        self.assertIsNone(feature(a,s,'current'));self.assertIsNone(feature(a,s,'raw'))
        s[2]=0
        with self.assertRaises(ValueError):feature(a,s,'current')
if __name__=='__main__':unittest.main()
