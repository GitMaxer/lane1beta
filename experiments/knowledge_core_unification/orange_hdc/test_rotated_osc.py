import unittest
import numpy as np
from rotated_osc import RotatedCarvedTensor,CompactMAP
class Rotation(unittest.TestCase):
 def test_involutive_inverse_and_context(self):
  s=RotatedCarvedTensor(3,16,3,8,False);x=(1,3);p,b=s.transform(x);y=s.factors(x)
  for j in range(3):np.testing.assert_array_equal((y[:,j]*b[j])[:,np.argsort(p[j])],s.fillers[:,j])
  self.assertFalse(np.array_equal(s.factors(x),s.factors(x[::-1])));s.write(x,2);self.assertEqual(s.scores(x).argmax(),2)
 def test_carve_and_correct(self):
  s=RotatedCarvedTensor(3,16,3,8,True);x=(1,3);z=s.factors(x);self.assertLess(np.max(np.abs(z@s.basis(x))),1e-7);s.write(x,2);s.trace-=s.binding(x,2);self.assertEqual(np.count_nonzero(s.trace),0);s.write(x,3);self.assertEqual(s.scores(x).argmax(),3)
 def test_map_compact_exact_rank(self):
  a=CompactMAP(5,4096,16,False);b=CompactMAP(5,4096,16,True)
  for i in range(40):a.write((i,i+2),i%16);b.write((i,i+2),i%16)
  np.testing.assert_array_equal(a.trace,b.trace);np.testing.assert_array_equal(a.scores((2,4)),b.scores((2,4)))
