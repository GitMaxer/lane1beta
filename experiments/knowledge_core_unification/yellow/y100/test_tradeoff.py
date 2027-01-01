import unittest
import numpy as np
from tradeoff import choose
from slab import margins
class TestTradeoff(unittest.TestCase):
 def test_unconstrained_preserves_read(self):
  x=np.array([1.,0.]);q=np.array([.5,1.]);Q=np.zeros((1,2));S=np.array([[.2,0.]])
  v,z,r=choose(x,q,Q,S,np.array([0]),np.array([.5,-.5]),1.,.001)
  self.assertGreaterEqual(float(q@v)+1e-10,float(q@z))
  self.assertGreaterEqual(float(x@v)+1e-10,float(x@z))
 def test_relaxed_constraint(self):
  x=np.array([1.,0.]);q=np.array([1.,1.]);Q=np.array([[-1.,0.],[0.,1.]]);S=np.array([[.15,0.],[.2,0.]])
  v,z,r=choose(x,q,Q,S,np.array([0,0]),np.array([.5,-.5]),1.,.001)
  a=margins(S+np.outer(Q@v,np.array([.5,-.5])),np.array([0,0]))
  self.assertGreaterEqual(float(q@v)+1e-10,float(q@z))
  self.assertGreaterEqual(float(x@v)+1e-10,float(x@z))
  self.assertTrue(np.all(a>=.001-1e-8))
  self.assertLessEqual(np.linalg.norm(v),1.+1e-8)
if __name__=="__main__":unittest.main()
