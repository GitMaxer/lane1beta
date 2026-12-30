import unittest
import numpy as np
from osc_recognition import CarvedTensor,OrderedMAP,normalize
class OSC(unittest.TestCase):
 def test_binding_score_identity(self):
  for d,p in ((8,2),(8,3)):
   for ordered in (False,True):
    s=CarvedTensor(3,d,p,8,ordered);x=(1,3);s.write(x,2);z=s.scores(x);self.assertAlmostEqual(float(z[2]),1.,places=5);self.assertEqual(z.argmax(),2);u=s.basis(x);self.assertLess(np.max(np.abs(s.factors(x)@u)),1e-7)
    if not ordered:np.testing.assert_array_equal(s.binding(x,2),s.binding(x[::-1],2))
    else:self.assertFalse(np.array_equal(s.binding(x,2),s.binding(x[::-1],2)))
 def test_reject_null_rank(self):
  with self.assertRaises(ValueError):normalize(np.zeros((2,3)))
  with self.assertRaises(ValueError):CarvedTensor(3,4,2,7,True).basis((1,2,3,4))
 def test_map_ordered(self):
  s=OrderedMAP(8,4096,16);x=(3,1);s.write(x,4);self.assertEqual(s.scores(x).argmax(),4);self.assertFalse(np.array_equal(s.mask(x),s.mask(x[::-1])))
