import unittest,numpy as np
from probe_recovery import choose_rect
from selection_many import choose_many
class T(unittest.TestCase):
 def test_parity_and_missing(self):
  r=np.random.default_rng(591);n=36;k=8;src=tuple(str(i)for i in range(n));ctx=[i//9 for i in range(n)];S=r.normal(size=(n,k));D=r.normal(size=(n,n,k));y=r.integers(0,k,n);cand=src[:18]
  a=choose_many(src,S,y,D,ctx,[0,1],6,eligible=set(cand))
  b=choose_rect(src,cand,S,y,D[:18],ctx,[0,1],6)
  self.assertEqual(a,b);self.assertEqual(len(b["before"]),36)
  # Missing current ONSET source may remain a vulnerability probe but
  # must not become an artificial candidate gradient.
  C=tuple(x for x in cand if x!="3");idx=[src.index(x)for x in C]
  v=choose_rect(src,C,S,y,D[idx],ctx,[0,1],6);self.assertNotIn("3",v["chosen"]);self.assertEqual(len(v["before"]),36)
 def test_undersupply(self):
  n=10;S=np.zeros((n,2));D=np.zeros((5,n,2))
  with self.assertRaises(ValueError):choose_rect(tuple(map(str,range(n))),tuple(map(str,range(5))),S,[0]*n,D,[0]*n,[0],12)
if __name__=="__main__":unittest.main()
