import unittest,numpy as np
from slab import intervals,project,margins
class Tests(unittest.TestCase):
 def test_hidden_competitor(self):
  S=np.array([[1.,0.,.99,0.]])
  e=np.array([-.1,-.2,.8,-.5]);lo,hi,m,f=intervals(S,[0],e,1)
  self.assertAlmostEqual(hi[0],0.);self.assertAlmostEqual(m[0],.01)
 def test_negative_ray_and_projection(self):
  X=np.eye(2);x=np.array([2.,1.]);z,r,meta=project(x,X,[-np.inf,-np.inf],[.1,np.inf]);self.assertTrue(np.allclose(z,[.1,1.]));self.assertTrue(np.allclose(r,[.1,.05]));self.assertFalse(meta["fallback"])
 def test_general_reconstruction(self):
  r=np.random.default_rng(128);X=r.normal(size=(11,6));S=r.normal(size=(11,13));y=np.argmax(S,axis=1);e=r.normal(size=13);x=r.normal(size=6)
  l,h,m,f=intervals(S,y,e,.3);z,ray,_=project(x,X,l,h);actual=margins(S+.3*np.outer(X@z,e),y)
  self.assertTrue(np.all(actual>=f-1e-8));self.assertLessEqual(np.linalg.norm(z-x),np.linalg.norm(ray-x)+1e-8)
 def test_unlearned_not_protected(self):
  l,h,m,f=intervals([[0.,2.]],[0],[-1.,1.],1)
  self.assertTrue(np.isneginf(l[0])and np.isposinf(h[0])and m[0]<0)
 def test_invalid(self):
  with self.assertRaises(ValueError):project([1],[[1]],[1],[2])
if __name__=="__main__":unittest.main()
