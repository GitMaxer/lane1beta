import unittest,numpy as np
from refine import refine
class T(unittest.TestCase):
 def test_balanced(self):
  r=np.random.default_rng(515);n=8;k=5;src=list(map(str,range(n)));ctx=[i%2 for i in range(n)];S=r.normal(size=(n,k));D=r.normal(size=(n,n,k));y=r.integers(0,k,n)
  x=refine(S,y,D,src,ctx,[0,1],2,set(src),["0","1","2","3"]);self.assertGreaterEqual(x["gain"],0);self.assertEqual(x["balanced_sets"],36);self.assertTrue(x["locally_optimal"]);self.assertGreaterEqual(x["exhaustive_utility"]+1e-10,x["refined_utility"])
 def test_exclude(self):
  n=4;S=np.zeros((n,2));D=np.zeros((n,n,2))
  with self.assertRaises(ValueError):refine(S,[0]*n,D,list("abcd"),[0,1,0,1],[0,1],1,set("abc"),["a","d"])
if __name__=="__main__":unittest.main()
