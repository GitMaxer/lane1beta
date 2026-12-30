import unittest
import numpy as np
from monomial_ghrr import MatrixMemory,MapMemory,same
class Matrices(unittest.TestCase):
 def test_exact_group_and_order(self):
  for m in(4,8):
   x=MatrixMemory(3,m,8);a=x.key((1,2,3));b=x.key((4,5));self.assertTrue(same(a.mul(b),x.key((1,2,3,4,5))));self.assertTrue(same(a.inv().mul(a),x.identity));np.testing.assert_array_equal(a.mul(b).dense(),a.dense()@b.dense());self.assertFalse(same(x.key((1,2)),x.key((2,1))));x.write((1,2),4);self.assertEqual(x.scores((1,2)).argmax(),4)
 def test_finite_group_collapse_and_repair(self):
  x=MatrixMemory(5,4,8);self.assertTrue(same(x.key((7,)*24),x.identity));self.assertTrue(same(x.key((8,)*24),x.key((7,)*24)));y=MatrixMemory(5,4,8,True);self.assertFalse(same(y.key((7,)*24),y.identity));self.assertFalse(same(y.key((7,)*24),y.key((8,)*24)))
 def test_strong_recursive_map(self):
  x=MapMemory(8,8,True);a=(1,2,3,4);b=x.key(a);np.testing.assert_array_equal(b*np.roll(x.unit(5),len(a)),x.key(a+(5,)));np.testing.assert_array_equal(np.roll(b,1)*x.unit(5),x.key((5,)+a));np.testing.assert_array_equal(np.roll(b*x.unit(1),-1),x.key(a[1:]));self.assertFalse(np.array_equal(x.key((1,2)),x.key((2,1))))
