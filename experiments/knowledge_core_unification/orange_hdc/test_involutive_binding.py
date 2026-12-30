import unittest,numpy as np
from involutive_binding import make
class InvolutionTests(unittest.TestCase):
 def test_exact_self_adjoint(self):
  r=np.random.default_rng(42)
  for d in(1,2,3,516,517):
   x=r.normal(size=(11,d));y=r.normal(size=d)
   for mode in('raw','shared','sign','swap'):
    t=make(42,d,('context A','giver'),mode);z=t.transform(x);self.assertTrue(np.array_equal(t.transform(z),x));self.assertTrue(np.allclose(z@t.transform(y),x@y,rtol=1e-14,atol=1e-12));self.assertTrue(np.allclose(z@y,x@t.transform(y),rtol=1e-14,atol=1e-12));self.assertEqual(np.count_nonzero(z),np.count_nonzero(x))
 def test_shared(self):
  a=make(42,516,('a',),'shared');b=make(42,516,('b',),'shared');self.assertTrue(np.array_equal(a.signs,b.signs));self.assertTrue(np.array_equal(a.index,b.index))
if __name__=='__main__':unittest.main()
