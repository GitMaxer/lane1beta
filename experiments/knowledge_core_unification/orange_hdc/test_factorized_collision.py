import unittest
import numpy as np
from factorized_bipolar import FactorizedBipolar
from factorized_collision import canonical,scores
class Collision(unittest.TestCase):
 def test_exact_product(self):
  for sh in((64,),(8,8),(8,8,8)):
   s=FactorizedBipolar(5,sh,29);x=(3,17);a=s.binding(x,3);z=np.array([np.sum(a.astype(np.int64)*s.binding(x,i))for i in range(29)]);np.testing.assert_array_equal(scores(s,3),z)
 def test_sign_degeneracy(self):
  s=FactorizedBipolar(7,(8,8,8),4)
  for b in s.books:b[2]=b[0];b[3]=b[0]
  s.books[0][2]^=255;s.books[1][2]^=255;s.books[2][3]^=255
  r=canonical(s);self.assertEqual(r['exact_duplicate_rows'],1);self.assertEqual(r['antipodal_rows'],1);z=scores(s,0);self.assertEqual(z[2],512);self.assertEqual(z[3],-512)
