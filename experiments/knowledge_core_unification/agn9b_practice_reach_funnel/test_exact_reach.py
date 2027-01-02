import unittest,numpy as np
from exact_reach import envelope,counts
class Reach(unittest.TestCase):
 def test_envelope(self):
  rng=np.random.default_rng(42);n=64
  g=rng.uniform(3,5,n);u=g-g.mean();rho=np.linalg.norm(u);u/=rho
  X=rng.normal(size=(n,2));X-=X.mean(0);X-=np.outer(u,u@X);Q=np.column_stack([u,np.linalg.qr(X)[0]]);d=Q[:,1]
  lo,hi=envelope(g,u,rho,d,Q,.4,.55)
  for _ in range(500):
   r=rng.normal(size=n);r-=r.mean();r-=Q@(Q.T@r);r*=rng.uniform(0,.55)/np.linalg.norm(r)
   y=g.mean()+rho*(np.cos(.4)*u+np.sin(.4)*(d+r)/np.linalg.norm(d+r))
   self.assertTrue(np.all(y>=lo-1e-12) and np.all(y<=hi+1e-12))
 def test_zero_and_counts(self):
  g=np.ones(4);a,b=envelope(g,g*0,0,g*0,np.empty((4,0)),0,.55);np.testing.assert_equal(a,b)
  r=counts([-1,1,-1,1],[-2,-1,-2,1],[1,2,-1,2],[1,1,1,0],[1,1,1,1],[0,1,0,1]);self.assertEqual((r['possible'],r['rise'],r['fall'],r['both']),(2,1,1,1))
