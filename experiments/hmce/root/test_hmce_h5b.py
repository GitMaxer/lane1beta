import unittest,numpy as np
from hmce_h5b import *
class Tests(unittest.TestCase):
 def test_no_false_cal(self):
  m=np.linspace(0,1,128);c=np.ones(128,bool);c[-1]=False;self.assertIsNone(qualify(m,c))
 def test_threshold_uses_only_cal(self):
  m=np.linspace(.001,1,128);c=m>.5;t=qualify(m,c);self.assertIsNotNone(t);r=metrics(m,c,t);self.assertEqual(r['accepted_wrong'],0);self.assertGreaterEqual(r['accepted'],20)
 def test_measured_no_hidden_identity(self):
  a,q=world(5101,100,0.,.02);m,c=measure(a,q,np.eye(64,dtype=np.float32),42);self.assertEqual(len(m),256);self.assertLess(int(c.sum()),256)
if __name__=='__main__':unittest.main()
