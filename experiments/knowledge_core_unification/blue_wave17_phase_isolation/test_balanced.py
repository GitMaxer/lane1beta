import unittest
import numpy as np
from .balanced import fit_balanced,groups
from .learned import metrics
class TestBalanced(unittest.TestCase):
 def test_orthogonality_and_rank(self):
  r=np.random.default_rng(92);a=r.normal(size=(8,8));b=r.normal(size=(8,8));a[:,4:]*=.1;b[:,:4]*=.1
  P,_=fit_balanced(a,[0]*4+[1]*4,b,[0]*4+[1]*4,blocks=(8,))
  self.assertLess(np.max(abs(P[0]@P[0]-P[0])),1e-9);self.assertAlmostEqual(np.trace(P[0]),4);self.assertGreater(metrics(a,b,P)['joint_energy'],.9)
 def test_source_equal_weight(self):
  r=np.random.default_rng(93);a=r.normal(size=(4,8));b=r.normal(size=(4,8));labels=[0,0,1,1]
  P,_=fit_balanced(a,labels,b,labels,blocks=(8,));a[:2]*=100
  Q,_=fit_balanced(a,labels,b,labels,blocks=(8,));self.assertLess(np.max(abs(P[0]-Q[0])),1e-8)
 def test_reject_one_group(self):
  self.assertRaises(ValueError,groups,np.ones((4,8)),[0]*4)
if __name__=='__main__':unittest.main()
