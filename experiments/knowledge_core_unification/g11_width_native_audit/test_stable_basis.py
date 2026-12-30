import unittest,numpy as np
from stable_basis import *
class Test(unittest.TestCase):
 def test_binding_conservation(self):
  base=initialize(128,4057);u=np.eye(64)[3];p=np.zeros(64)
  for w in (256,512,1024,4096):
   B,E,T=initialize(w,4057);np.testing.assert_equal(B,base[0]);np.testing.assert_equal(T,base[2]);np.testing.assert_allclose(reduced_basis(E),B,atol=2e-15,rtol=0);np.testing.assert_allclose(binding(u,p,reduced_basis(E)),binding(u,p,B),atol=2e-15,rtol=0)
 def test_variance_and_nontrivial_groups(self):
  for w in (256,512,1024):
   B,E,T=initialize(w,71);self.assertLess(abs(float(E.var())*w-1),.05);self.assertGreater(float(np.linalg.norm(E[:128]-E[128:256])),1.)
 def test_immutable(self):
  for x in initialize(512,1):
   with self.assertRaises(ValueError):x.setflags(write=True)
 def test_unknown_type_and_shape(self):
  for w in (True,0,129,8192):
   with self.assertRaises(ValueError):initialize(w,1)
  with self.assertRaises(ValueError):initialize(256,-1)
  with self.assertRaises(ValueError):reduced_basis(np.ones((256,256),dtype=np.float32))
 def test_nonconstant_distinct_directions(self):
  B,E,T=initialize(256,77);z=np.zeros(64);u=np.eye(64);self.assertTrue(np.allclose(binding(z,z,B),0));self.assertGreater(np.linalg.norm(binding(u[1],z,B)-binding(u[2],z,B)),.5)
 def test_binding_bad_dtype(self):
  B,E,T=initialize(256,1)
  with self.assertRaises(ValueError):binding(np.zeros(64,dtype=np.uint8),np.zeros(64),B)
 def test_finite_overflow_refused(self):
  B,E,T=initialize(256,1)
  with self.assertRaises(ValueError):binding(np.full(64,1e308),np.zeros(64),B)
  with self.assertRaises(ValueError):binding(np.zeros(64),np.zeros(64),np.full((128,256),1e308))
if __name__=='__main__':unittest.main()
