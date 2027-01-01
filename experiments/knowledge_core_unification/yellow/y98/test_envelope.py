import unittest
import numpy as np
from slab import margins
from slack import interpolate as dense
from envelope import compile_debt,interpolate
class TestEnvelope(unittest.TestCase):
 def test_random_full_parity(self):
  r=np.random.default_rng(998)
  for n in (1,4,36):
   for _ in range(8):
    Q=r.normal(size=(n,16));S=r.normal(size=(n,257));y=r.integers(0,257,n);S[np.arange(n),y]=np.max(S,axis=1)+r.uniform(-.3,.3,n)
    x=r.normal(size=16);z=np.zeros_like(x);e=r.normal(size=257);g=.1;f=np.clip(margins(S,y),0.,.05)
    fn,m=compile_debt(x,z,Q,S,y,e,g,f);pos=margins(S,y)>0
    for t in (0.,.01,.25,.5,.75,.99,1.):
     s=S+g*np.outer(Q@((1-t)*z+t*x),e);d=float(np.maximum(f[pos]-margins(s,y)[pos],0.).sum())
     self.assertAlmostEqual(fn(t),d,places=10)
    for frac in (0.,.25,.5,1.):
     a,am=dense(x,z,Q,S,y,e,g,f,frac);b,bm=interpolate(x,z,Q,S,y,e,g,f,frac)
     self.assertTrue(np.allclose(a,b,rtol=0.,atol=1e-10))
    self.assertLessEqual(m["retained_lines"],m["rival_lines"])
 def test_exclude_target(self):
  q=np.array([[1.]]);x=np.array([1.]);z=np.array([0.]);s=np.array([[1.,0.]]);f=np.array([.05]);e=np.array([1.,0.])
  fn,m=compile_debt(x,z,q,s,np.array([0]),e,1.,f)
  self.assertEqual(m["retained_lines"],0);self.assertEqual(fn(1.),0.)
  with self.assertRaises(ValueError):fn(1.001)
if __name__=="__main__":unittest.main()
