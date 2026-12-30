import unittest
import numpy as np
from factorized_bipolar import FactorizedBipolar
class Factorized(unittest.TestCase):
 def test_exact_contraction(self):
  for shape in((64,),(8,8),(8,8,8)):
   for seed in range(4):
    s=FactorizedBipolar(seed,shape,19);r=np.random.default_rng(seed);s.trace=r.integers(-30000,30000,size=shape,dtype=np.int16)
    for i in range(6):
     x=(i,17);oracle=np.array([np.sum(s.trace.astype(np.int64)*s.binding(x,p))for p in range(19)]);np.testing.assert_array_equal(s.scores(x),oracle)
 def test_update_lifecycle(self):
  for shape in((64,),(8,8),(8,8,8)):
   s=FactorizedBipolar(31,shape,8);x=(1,3);s.insert(x,0,2);self.assertEqual(s.verified(x,0),2);old=s.trace.copy()
   with self.assertRaises(ValueError):s.replace(x,0,3,1,7)
   np.testing.assert_array_equal(old,s.trace);s.replace(x,0,2,1,7);self.assertIsNone(s.verified(x,0));self.assertEqual(s.verified(x,1),7);s.retract(x,1,7,2);self.assertFalse(s.trace.any());self.assertIsNone(s.verified(x,1))
   with self.assertRaises(ValueError):s.insert(x,2,7)
   s.insert(x,3,7);self.assertEqual(s.verified(x,3),7)
 def test_overflow_atomic(self):
  s=FactorizedBipolar(3,(8,8),8);x=(1,2);b=s.binding(x,3);s.trace=np.where(b>0,32767,-32768).astype(np.int16);old=s.trace.copy()
  with self.assertRaises(ValueError):s.insert(x,0,3)
  np.testing.assert_array_equal(old,s.trace);self.assertFalse(s.directory)
