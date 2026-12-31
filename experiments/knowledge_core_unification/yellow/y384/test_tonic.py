import unittest
import numpy as np
from .tonic import allocate,rotate
class Test(unittest.TestCase):
 def test_mass_bounds_histogram(self):
  for seed in range(32):
   x=np.random.default_rng(seed).random(128);a=allocate(x)
   self.assertEqual(float(a.astype(float).sum()),192.);self.assertGreaterEqual(a.min(),0);self.assertLessEqual(a.max(),6)
   for z in (0,1):np.testing.assert_array_equal(np.sort(rotate(a,z)),np.sort(a))
   self.assertGreater(float(np.corrcoef(a,x)[0,1]),.5)
 def test_uniform_and_bad(self):
  np.testing.assert_array_equal(allocate(np.ones(128)),np.full(128,1.5,dtype='f4'))
  for x in (np.ones(127),np.full(128,-1.),np.full(128,np.nan),np.full(128,1e308)):
   with self.assertRaises(ValueError):allocate(x)
 def test_sham_and_float32_range(self):
  a=allocate(np.linspace(0,float(np.finfo('f4').max),128,dtype=float));self.assertEqual(float(a.astype(float).sum()),192.)
  for bad in (np.full(128,np.nan),np.full(128,-1.),np.full(128,1.),np.full(128,1.5001)):
   with self.assertRaises(ValueError):rotate(bad,0)
  for zone in (True,False,0.,2):
   with self.assertRaises(ValueError):rotate(a,zone)
if __name__=='__main__':unittest.main()
