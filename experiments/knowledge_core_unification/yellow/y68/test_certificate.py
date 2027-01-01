import unittest,numpy as np
from certificate import bounds,update_bound,certified,stream_bounds
class T(unittest.TestCase):
 def test_deterministic_bounds(self):
  r=np.random.default_rng(42);W=r.normal(size=(516,257));X=r.normal(size=(12,516));U,O=bounds(W,X,[0,1,2]);self.assertTrue(np.all((X@W[:,O]).max(axis=1)<=U))
  a=r.normal(size=(12,2));E=r.normal(size=(2,len(O)));D=a[:,0,None]*E[0]+a[:,1,None]*E[1]
  self.assertTrue(np.all(D.max(axis=1)<=update_bound(a,E)))
 def test_stream(self):
  r=np.random.default_rng(815);W=r.normal(size=(516,257)).astype(np.float32);X=r.normal(size=(12,516));U,O=bounds(W,X,[0,1,2]);v,idx,peak=stream_bounds(W,X,[0,1,2],chunk=31);np.testing.assert_array_equal(O,idx);np.testing.assert_allclose(U,v,atol=1e-10,rtol=0);self.assertLessEqual(peak,516*31*8);self.assertTrue(np.all((X@W[:,O]).max(axis=1)<=v))
 def test_hidden_rival_never_certified(self):
  W=np.array([[0.,2.,3.],[0.,0.,0.]]);X=np.array([[1.,0.]]);U,O=bounds(W,X,[0,1]);self.assertFalse(certified(X@W[:,:2],[0],U)[0])
 def test_separable_certified(self):
  W=np.array([[2.,3.,.1],[0.,0.,0.]]);X=np.array([[1.,0.]]);U,O=bounds(W,X,[0,1]);self.assertTrue(certified(X@W[:,:2],[0],U)[0])
if __name__=="__main__":unittest.main()
