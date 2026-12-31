import unittest,itertools,numpy as np
from .optimal import min_squared,solve
from ..y385.budget import fence
class Test(unittest.TestCase):
 def test_brute(self):
  r=np.random.default_rng(42)
  for _ in range(120):
   lo=r.integers(0,4,4);hi=lo+r.integers(0,4,4);b=int(r.integers(lo.sum(),hi.sum()+1))
   x=min_squared(lo,hi,b);best=min(sum(i*i for i in v) for v in itertools.product(*(range(a,c+1) for a,c in zip(lo,hi))) if sum(v)==b)
   self.assertEqual(int((x*x).sum()),best)
 def test_128(self):
  for seed in range(16):
   r=np.random.default_rng(seed);g=r.normal(0,3,128);k=r.uniform(.2,1,128);e=r.random(128)>.1;s=(g>0)&e
   # Modify feasible mask using a mass-preserving current perturbation.
   delta=np.zeros(128);delta[:8]=1.25;delta[8:16]=-1.25;s=(g+k*delta>0)&e
   a=fence(g,k,e,s);b=solve(g,k,e,s);self.assertEqual(a is None,b is None)
   if a is not None:self.assertLessEqual(np.sum((b[0]-1.5)**2),np.sum((a[0]-1.5)**2)+1e-12)
if __name__=='__main__':unittest.main()
