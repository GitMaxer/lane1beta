import unittest,numpy as np
from contrast_credit import conditioned_map
from receptor import DIM
class Contrast(unittest.TestCase):
 def test_no_feature_difference_no_update(self):
  g,r=conditioned_map([(np.zeros(DIM),np.ones(3))],np.empty((DIM,0)),3);self.assertEqual(np.linalg.norm(g),0.);self.assertEqual(r['contrast_rows'],0)
 def test_protect_exact(self):
  x=np.eye(DIM);g,r=conditioned_map([(x[0]+x[1],np.array([.5,-.5,0.]))],x[:1].T,3);np.testing.assert_allclose(g@x[0],0,atol=1e-12);self.assertGreater(np.linalg.norm(g@x[1]),0);np.testing.assert_allclose(g@x[2],0,atol=1e-12)
 def test_opposite_directions_cohere(self):
  x=np.eye(DIM)[1];v=np.array([1.,-1.]);a,_=conditioned_map([(x,v)],np.empty((DIM,0)),2);b,_=conditioned_map([(-x,-v)],np.empty((DIM,0)),2);np.testing.assert_allclose(a,b)
if __name__=='__main__':unittest.main()
