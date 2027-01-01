import unittest,numpy as np
from selector import choose
class T(unittest.TestCase):
 def run_case(self,hidden=False,tie=False):
  r=np.random.default_rng(77);n=18;k=4;v=9
  P=tuple(str(i)for i in range(n));ctx=[i%2 for i in range(n)]
  W=np.zeros((516,v),np.float32);W[0,0]=6;W[0,1]=5;W[0,2]=4
  if hidden:W[0,8]=10
  X=np.zeros((n,516));X[:,0]=1;y=np.zeros(n,dtype=int)
  C=r.normal(0,.01,(n,2,n));G=np.ones((n,2));E=np.zeros((n,2,v));E[:,:,0]=1;E[:,:,1]=-1
  if tie:C.fill(0)
  return choose(W,X,y,C,G,E,P,P,ctx,[0,1],6,[0,1,2],lambda:{"exact_full_fallback":True})
 def test_clear(self):self.assertEqual(self.run_case()["mode"],"certified_shortlist")
 def test_hidden(self):self.assertEqual(self.run_case(hidden=True)["reason"],"unresolved_current_omitted_rival")
 def test_tie(self):self.assertEqual(self.run_case(tie=True)["reason"],"near_tied_numerical_utility")
if __name__=="__main__":unittest.main()
