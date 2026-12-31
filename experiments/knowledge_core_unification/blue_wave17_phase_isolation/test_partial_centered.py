import unittest
import numpy as np
from .partial_centered import attenuation,apply
class TestPartial(unittest.TestCase):
 def test_energy_floor(self):
  u=np.array([1.,0.]);x=np.array([[np.sqrt(.875),np.sqrt(.125)]])
  a=attenuation(.125);z=apply(x,u,a)
  self.assertAlmostEqual(float(np.sum(z*z)),.7)
  self.assertGreater(a,0);self.assertLess(a,1)
 def test_self_adjoint(self):
  r=np.random.default_rng(42);u=r.normal(size=16);u/=np.linalg.norm(u);x=r.normal(size=16);y=r.normal(size=16);a=attenuation(.16)
  self.assertAlmostEqual(float(x@apply(y,u,a)),float(apply(x,u,a)@y));self.assertLessEqual(np.linalg.norm(apply(x,u,a)),np.linalg.norm(x)+1e-12)
 def test_boundary(self):
  self.assertEqual(attenuation(.95),1.)
  self.assertRaises(ValueError,attenuation,-1.)
if __name__=='__main__':unittest.main()
