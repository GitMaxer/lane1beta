import unittest
import numpy as np
from banked_bipolar import BankedBipolar
from benchmark_banked_bipolar import raw_score,collision
class Banks(unittest.TestCase):
 def test_exact_and_rollback(self):
  s=BankedBipolar(5,((32,64),)*2,16);x=(1,3);s.insert(x,0,9);self.assertEqual(s.verified(x,0),9);old=[b.trace.copy()for b in s.banks]
  with self.assertRaises(ValueError):s.replace(x,0,4,1,3)
  for a,b in zip(old,s.banks):np.testing.assert_array_equal(a,b.trace)
  s.replace(x,0,9,1,3);self.assertEqual(s.verified(x,1),3);z=s.scores(x);np.testing.assert_array_equal(z,raw_score(s,3));s.retract(x,1,3,2);self.assertTrue(all(not b.trace.any()for b in s.banks));self.assertEqual(collision(s)['distinct'],16)
 def test_late_bank_overflow_no_partial(self):
  s=BankedBipolar(6,((32,64),)*2,16);x=(1,3);b=s.banks[-1];b.trace=np.where(b.binding(x,3)>0,32767,-32768).astype(np.int16);old=[b.trace.copy()for b in s.banks]
  with self.assertRaises(ValueError):s.insert(x,0,3)
  for a,b in zip(old,s.banks):np.testing.assert_array_equal(a,b.trace)
  self.assertFalse(s.directory)
