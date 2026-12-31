import unittest,numpy as np
from .wave21_credit_residual import transform
class CreditResidualTests(unittest.TestCase):
 def test_norm_and_matched_angle(self):
  x=np.array([1.,2.,3.,0.]);m=np.array([4.,1.,0.,0.]);a,angle=transform(x,m,.75);b,theta=transform(x,m,.75,np.random.default_rng(42));self.assertAlmostEqual(np.linalg.norm(a),np.linalg.norm(x),places=12);self.assertAlmostEqual(np.linalg.norm(b),np.linalg.norm(x),places=12);self.assertEqual(angle,theta);self.assertAlmostEqual(float(a@x),float(b@x),places=12);self.assertNotEqual(float(a@m),float(b@m))
 def test_zero_and_collinear_no_new_information(self):
  x=np.array([0.,1.,0.]);a,angle=transform(x,np.zeros(3),.75);self.assertTrue(np.array_equal(a,x));self.assertEqual(angle,0.);b,_=transform(x,x,.75);self.assertTrue(np.array_equal(b,x))
if __name__=='__main__':unittest.main()
