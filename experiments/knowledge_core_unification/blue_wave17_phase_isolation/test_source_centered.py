import unittest
import numpy as np
from .source_centered import axis,project,score
class TestCenter(unittest.TestCase):
 def test_common_deletion(self):
  r=np.random.default_rng(42);u=np.eye(8)[0];X=np.stack([u*10+np.eye(8)[i+1]+r.normal(size=8)*.001 for i in range(3)for _ in range(3)])
  g=[i for i in range(3)for _ in range(3)];m=np.ones(8,dtype=bool);a=axis(X,g,m);Y=project(X,a)
  self.assertLess(np.max(abs(Y@a)),1e-9);self.assertLess(np.max(abs(project(Y,a)-Y)),1e-9)
  s=score(X,g,m,a);self.assertGreater(s['between_retained'],.99);self.assertGreater(s['relative_contrast_gain'],10)
 def test_qualification_minimum(self):
  self.assertRaises(ValueError,axis,np.eye(4),[0,0,1,1],np.ones(4,dtype=bool))
if __name__=='__main__':unittest.main()
