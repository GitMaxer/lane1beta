import unittest
import numpy as np
from max_support_credit import max_support
class Maximum(unittest.TestCase):
 def test_single_slab(self):
  x=np.array([.8,.6]);A=np.array([[1.,0.]]);l=np.array([-.2]);u=np.array([.3]);y,z=max_support(A,l,u,x,np.array([.3,.6]));np.testing.assert_allclose(y,[.3,np.sqrt(.91)],atol=1e-6);self.assertLessEqual(np.linalg.norm(y),1+1e-8)
 def test_two_slabs_and_grid(self):
  x=np.array([.7,.6,.4]);A=np.array([[1.,0,0],[0,1.,0]]);l=np.array([-.2,-.4]);u=np.array([.2,.3]);y,_=max_support(A,l,u,x,np.array([.2,.3,.4]));R=np.linalg.norm(x);np.testing.assert_allclose(y,[.2,.3,np.sqrt(R*R-.13)],atol=1e-6);p=np.linspace(-.2,.2,201);q=np.linspace(-.4,.3,201);P,Q=np.meshgrid(p,q);best=np.max(x[0]*P+x[1]*Q+x[2]*np.sqrt(R*R-P*P-Q*Q));self.assertGreaterEqual(x@y+1e-8,best)
 def test_full_rank_degenerate(self):
  x=np.array([1.,0.]);A=np.eye(2);y,_=max_support(A,np.array([-.2,-.2]),np.array([.2,.2]),x,np.array([.2,0.]));self.assertAlmostEqual(y[0],.2,places=7);self.assertLessEqual(np.linalg.norm(y),1)
