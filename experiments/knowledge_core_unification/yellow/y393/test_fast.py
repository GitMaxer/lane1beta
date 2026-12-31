import unittest,numpy as np
from .fast import fast
from ..y391.guard import choose
class Test(unittest.TestCase):
 def test_equal_objective(self):
  r=np.random.default_rng(42)
  for _ in range(80):
   g=r.normal(-1,2,128);k=r.uniform(.2,.8,128);e=r.random(128)>.1;p=r.random(128);n=int((e&(g>0)).sum())
   a,s=choose(g,k,e,p,n,limit=2.);b,t,skip=fast(g,k,e,p,n,limit=2.)
   self.assertEqual(a is None,b is None)
   if a is not None:
    self.assertEqual(int(b[1].sum()),n);self.assertEqual(float(b[0].sum()),192.);self.assertAlmostEqual(float(p[a[1]].sum()),float(p[b[1]].sum()),places=8)
if __name__=='__main__':unittest.main()
