import unittest,numpy as np
from .budget_profile import profile,compare
class Test(unittest.TestCase):
 def test_fit_only(self):
  a=np.zeros((3,8,2),dtype=int);a[1]=1;a[2]=3;p=profile(a)
  np.testing.assert_array_equal(p['median'],a[1]);r=compare(p['median'],a[2],p['minimum'],p['maximum']);self.assertEqual(r['absolute_error'],32);self.assertEqual(r['envelope_covered'],16)
 def test_shape(self):
  with self.assertRaises(ValueError):profile(np.zeros((1,7,2),int))
if __name__=='__main__':unittest.main()
