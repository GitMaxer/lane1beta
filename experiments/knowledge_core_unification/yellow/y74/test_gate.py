import unittest,numpy as np
from gate import evaluate
class Tests(unittest.TestCase):
 def case(self,sign):
  W=np.zeros((18,20),np.float32);keys=[f"train-{i}"for i in range(18)];X=np.eye(18);W[:,0]=1
  feat=dict(zip(keys,X));t={k:0 for k in keys};hist={}
  for k,x in feat.items():
   e=np.zeros(20);e[0]=sign;e[1]=-sign;hist[k]=[(x,e,.2),(x,e,.2)]
  return evaluate(W,feat,t,hist,keys[:4])
 def test_positive(self):self.assertEqual(self.case(1)["status"],"PROPOSE_CURRENT_VALIDATION")
 def test_harm(self):self.assertEqual(self.case(-1)["status"],"ABSTAIN_NONPOSITIVE")
 def test_incomplete(self):
  with self.assertRaises(ValueError):evaluate(np.zeros((2,2),np.float32),{}, {},{},[])
if __name__=="__main__":unittest.main()
