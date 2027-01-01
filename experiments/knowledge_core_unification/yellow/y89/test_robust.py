import unittest,numpy as np
from robust import bounds
class T(unittest.TestCase):
 def test_bounded_samples(self):
  r=np.random.default_rng(16);W=r.normal(size=(5,13)).astype(np.float32);x=r.normal(size=5);rad=.4;l,h=bounds(W,x,4,rad)
  for _ in range(50):
   d=r.normal(size=5);d*=rad/np.linalg.norm(d)*r.uniform();s=(x+d)@W.astype(np.float64);m=s[4]-max(np.delete(s,4));self.assertGreaterEqual(m,l-1e-12);self.assertLessEqual(m,h+1e-12)
 def test_zero(self):
  W=np.array([[2.,1.,0.]],np.float32);self.assertEqual(bounds(W,[1.],0,0),(1.,1.))
 def test_negative_radius(self):
  with self.assertRaises(ValueError):bounds(np.eye(2),[1.,2.],0,-1)
if __name__=="__main__":unittest.main()
