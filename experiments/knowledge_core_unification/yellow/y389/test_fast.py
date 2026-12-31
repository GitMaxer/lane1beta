import unittest,numpy as np
from .fast import fast,adaptive
from ..y387.allocator import optimize
class Test(unittest.TestCase):
 def test_equal(self):
  r=np.random.default_rng(42)
  for _ in range(120):
   g=r.normal(-1,2,128);k=r.uniform(.05,1,128);e=r.random(128)>.1;s=e&(g>0);b=r.random(128)
   ref=optimize(g,k,e,s,b);q,n=fast(g,k,e,s,b)
   np.testing.assert_array_equal(ref[0],q[0]);self.assertEqual(ref[1],q[1]);self.assertLessEqual(n,q[1]['checked']);a,_=adaptive(g,k,e,s,b);np.testing.assert_array_equal(ref[0],a[0]);self.assertEqual(ref[1],a[1])
if __name__=='__main__':unittest.main()
