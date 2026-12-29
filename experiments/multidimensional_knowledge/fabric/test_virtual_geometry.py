import unittest
from virtual_geometry import *
class Tests(unittest.TestCase):
 def test_shape(self):
  self.assertEqual(V**A,281474976710656);self.assertEqual(D,192)
 def test_quotient(self):
  r=np.random.default_rng(42);x=r.integers(0,V,(256,A));w=World(999);y=w.endpoint(x)
  m=Algebra(x[:200],y[:200,:,0],5,x[200:],y[200:,:,0])
  for v in x[220:]:
   s=partial_sets(v,'four',r);q=np.array(list(itertools.product(*s)));a=set(m.point(q));p=next(iter(a)) if len(a)==1 and -1 not in a else -1
   self.assertEqual(m.partial(s),p)
 def test_conflict(self):
  r=np.random.default_rng(42);x=r.integers(0,V,(256,A));w=World(999);y=w.endpoint(x)
  m=Algebra(x[:200],y[:200,:,6],5,x[200:],y[200:,:,6]);self.assertEqual(m.partial([(0,)]*A),-1)
 def test_permutation(self):
  r=np.random.default_rng(42);x=r.integers(0,V,(512,A));w=World(999);y=w.endpoint(x)
  m=Algebra(x[:256],y[:256,:,1],5,x[256:384],y[256:384,:,1])
  self.assertTrue(np.all(m.point(x[384:])==y[384:,0,1]))
if __name__=='__main__':unittest.main()
