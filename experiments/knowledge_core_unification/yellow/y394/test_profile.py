import unittest,numpy as np
from .budget_profile import profile,compare
class Test(unittest.TestCase):
 def test_fit_only(self):
  a=np.zeros((3,8,2),dtype=int);a[1]=1;a[2]=3;p=profile(a)
  np.testing.assert_array_equal(p['median'],a[1]);r=compare(p['median'],a[2],p['minimum'],p['maximum']);self.assertEqual(r['absolute_error'],32);self.assertEqual(r['envelope_covered'],16)
 def test_shape(self):
  with self.assertRaises(ValueError):profile(np.zeros((1,7,2),int))
 def test_invalid_comparison_counts(self):
  a=np.zeros((8,2),dtype=int)
  for bad in (np.full((8,2),-1),np.full((8,2),129),np.full((8,2),2**64-1,dtype=np.uint64),np.ones((8,2),dtype=bool)):
   for pos in range(4):
    args=[a]*4;args[pos]=bad
    with self.assertRaises(ValueError):compare(*args)
if __name__=='__main__':unittest.main()
