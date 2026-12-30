import unittest,numpy as np
from experiment_a29 import retrieval_score,calibration,combine
class Test(unittest.TestCase):
 def test_dual_gate(self):
  c=np.array([[.9,.8,.7,.1]]);i=np.array([[0,0,0,1.]]);p,s,e=retrieval_score(None,c,i,1.,True);self.assertEqual(p[0],3);self.assertFalse(e[0])
 def test_calibration(self):
  p=np.array([0,1,0,1]);s=np.array([.9,.8,.2,.1]);y=np.array([0,1,-1,-1]);key,t,fa=calibration(p,s,np.ones(4,bool),y);self.assertEqual(fa,0);self.assertGreater(t,.2)
if __name__=='__main__':unittest.main()
