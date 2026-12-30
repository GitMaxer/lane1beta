import unittest
import numpy as np
from geometry import decompose, select_coeff
class TestGeometry(unittest.TestCase):
 def test_orthogonality_and_controls(self):
  D=np.array([[1.,2.,3.],[3.,1.,-1.],[2.,-3.,1.],[1.,4.,-2.],[2.,1.,3.],[-1.,2.,1.]])
  p,r,w,ids=decompose(D,[0,0,0,1,1,1])
  np.testing.assert_allclose(p+r,D,atol=1e-12)
  np.testing.assert_allclose(np.sum(p*r,axis=1),0.,atol=1e-12)
  np.testing.assert_allclose(np.sum(p*w,axis=1),0.,atol=1e-12)
  np.testing.assert_allclose(np.linalg.norm(r,axis=1),np.linalg.norm(w,axis=1),atol=1e-12)
  self.assertEqual(ids,[1,2,0,4,5,3])
 def test_degenerate_sham_refused(self):
  with self.assertRaises(AssertionError):decompose(np.array([[1.,2.,3.],[3.,1.,-1.]]),[0,0])
 def test_separate_gain_and_abstention(self):
  S=np.array([[0.,1.],[0.,1.]])
  T=np.array([[2.,0.],[-1.,0.]])
  U=np.array([[-1.,0.],[-1.,0.]])
  p=np.array([[1.,0.],[1.,0.]])
  r=np.array([[0.,1.],[0.,1.]])
  c,d,m=select_coeff(S,T,U,np.array([0,0]),p,r,[(0.,0.),(1.,0.),(0.,1.),(1.,1.)])
  np.testing.assert_array_equal(c,[[1.,0.],[0.,0.]])
  np.testing.assert_array_equal(d,[[1.,0.],[0.,0.]])
  np.testing.assert_allclose(m,[1.,-1.])
if __name__=="__main__":unittest.main()
