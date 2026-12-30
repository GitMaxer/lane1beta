import unittest
import numpy as np
from counter_lattice import invalid,read_view
from banked_bipolar import BankedBipolar
class Lattice(unittest.TestCase):
 def test_exact_lifecycle(self):
  b=BankedBipolar(5,((32,32),)*4,32)
  for i in range(10):
   b.insert((i,1),0,i);self.assertFalse(any(invalid(x.trace.ravel(),i+1).any()for x in b.banks))
  b.replace((1,1),0,1,1,22);self.assertFalse(any(invalid(x.trace.ravel(),10).any()for x in b.banks));b.retract((1,1),1,22,2);self.assertFalse(any(invalid(x.trace.ravel(),9).any()for x in b.banks))
 def test_damage_and_no_mutation(self):
  x=np.array([-32768,-4,-3,0,1,3,5],dtype=np.int16);q,m=read_view(x,3);np.testing.assert_array_equal(m,[True,True,False,True,False,False,True]);np.testing.assert_array_equal(q,[0,0,-3,0,1,3,0]);self.assertEqual(x[0],-32768)
  with self.assertRaises(ValueError):invalid(x,True)
