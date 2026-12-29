import unittest
from compiled_atoms import *
from online_algebra import *
class Tests(unittest.TestCase):
 def setUp(self):
  r=np.random.default_rng(42);self.b=OnlineBasis(Schema());self.x=[tuple(map(int,x))for x in r.integers(0,16,(256,12))]
  self.v=[tuple(map(int,x))for x in r.integers(0,16,(128,12))];self.y=[sum(x)%5 for x in self.v]
  for i,x in enumerate(self.x):self.b.apply(f"e{i}",f"s{i}","append",-1,x,sum(x)%5)
  self.c=CompiledAtoms(self.b,self.v,self.y)
 def test_exact(self):self.assertTrue(np.array_equal(self.c.point(self.v),self.b.predict(self.v,self.v,self.y)))
 def test_unknown(self):
  x=list(self.v[0]);x[1]=99;self.assertEqual(self.c.point([x])[0],-1)
 def test_stale(self):
  self.b.add_atom(1);self.assertFalse(self.c.current);self.assertEqual(self.c.point(self.v[:1])[0],-1)
 def test_readonly(self):
  with self.assertRaises(ValueError):self.c.res[0,0]=1
if __name__=='__main__':unittest.main()
