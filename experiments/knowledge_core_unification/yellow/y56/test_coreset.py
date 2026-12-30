import unittest,numpy as np
from coreset import gram,choose
class T(unittest.TestCase):
 def test_dense_oracle(self):
  r=np.random.default_rng(413);Z=r.normal(size=(8,2,9));E=r.normal(size=(8,2,37));g=r.normal(size=(8,2));A=np.array([sum(g[i,p]*np.outer(Z[i,p],E[i,p])for p in range(2)).ravel()for i in range(8)]);G=gram(Z,E,g);np.testing.assert_allclose(G,A@A.T,rtol=1e-12,atol=1e-10)
  s=list(map(str,range(8)));c=[i%2 for i in range(8)];a=choose(G,s,c,[0,1],2);h=A.mean(axis=0)*4;chosen=[]
  for _ in range(2):
   for j in (0,1):
    i=min((i for i in range(8)if i%2==j and i not in chosen),key=lambda i:(np.linalg.norm(h-A[i])**2,s[i]));chosen.append(i);h-=A[i]
  self.assertEqual(a["chosen"],[s[i]for i in chosen]);self.assertAlmostEqual(a["residual_sq"],float(h@h),places=8)
 def test_ties(self):
  a=choose(np.ones((4,4)),["d","c","b","a"],[0,1,0,1],[0,1],1);self.assertEqual(a["chosen"],["b","a"])
if __name__=="__main__":unittest.main()
