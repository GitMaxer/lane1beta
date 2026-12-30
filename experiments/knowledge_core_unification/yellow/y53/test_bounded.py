import unittest,numpy as np
from bounded_utility import choose
class T(unittest.TestCase):
 def test_general_signed(self):
  for seed in range(8):
   r=np.random.default_rng(seed);n,k=12,257;S=r.normal(size=(n,k));y=r.integers(0,k,n);C=r.normal(size=(n,n,2));E=r.normal(size=(n,2,k));args=(list(map(str,range(n))),S,y,C,E,[i%2 for i in range(n)],[0,1],3,list(set(y)))
   a=choose(*args);b=choose(*args,screen=False);self.assertEqual(a["chosen"],b["chosen"]);self.assertEqual(a["after"],b["after"]);self.assertEqual(a["objective"],b["objective"])
 def test_exclusion_and_ties(self):
  n,k=8,101;S=np.zeros((n,k));y=np.zeros(n,int);S[:,0]=1;S[:,1]=.9;E=np.zeros((n,2,k));C=np.ones((n,n,2))
  for j in range(n):E[j,0,0]=j
  args=(list(map(str,range(n))),S,y,C,E,[i%2 for i in range(n)],[0,1],2,[0,1]);a=choose(*args);b=choose(*args,screen=False);self.assertEqual(a["chosen"],b["chosen"]);self.assertGreater(a["screened"],0)
  E.fill(0);a=choose(*args);b=choose(*args,screen=False);self.assertEqual(a["chosen"],b["chosen"]);self.assertEqual(a["screened"],0)
 def test_contract(self):
  S=np.zeros((2,3));C=np.ones((2,2,2));E=np.zeros((2,2,3))
  with self.assertRaises(ValueError):choose(["a","b"],S,[2,0],C,E,[0,1],[0,1],1,[0])
if __name__=="__main__":unittest.main()
