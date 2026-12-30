import unittest
import numpy as np
from quaternion_ghrr import QuaternionMemory,mul,conj,norm
class Quaternions(unittest.TestCase):
 def test_binding_inverse_order(self):
  for mode in (False,True):
   s=QuaternionMemory(7,8,mode);a=s.key((1,2,3));b=s.key((4,5));np.testing.assert_allclose(mul(a,b),s.key((1,2,3,4,5)),atol=2e-6,rtol=0);np.testing.assert_allclose(mul(a,conj(a)),s.identity,atol=2e-6,rtol=0);q=norm(a.astype(np.float64));np.testing.assert_allclose(mul(q,conj(q)),s.identity,atol=2e-15,rtol=0);self.assertGreater(float(np.linalg.norm(s.key((1,2))-s.key((2,1)))),1.);self.assertGreater(float(np.linalg.norm(s.key((1,)*24)-s.identity)),1.);s.write((1,2),3);self.assertEqual(s.scores((1,2)).argmax(),3)
