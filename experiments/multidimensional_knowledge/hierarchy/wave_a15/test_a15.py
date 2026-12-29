import unittest,numpy as np
from experiment_a15 import context_basis,calibrate
class Test(unittest.TestCase):
 def test_no_unknown_evidence(self):
  v=np.ones((5,2));y=np.ones((5,2),bool);t,m=calibrate(v,y,np.zeros((5,2),bool),True);self.assertTrue(np.isinf(t));self.assertFalse(m['supported'])
 def test_supported_class_gate(self):
  v=np.r_[np.ones((10,1)),np.zeros((20,1))];y=np.r_[np.ones((10,1),bool),np.zeros((20,1),bool)];u=np.zeros((30,2),bool);u[10:20,0]=1;u[20:,1]=1;t,m=calibrate(v,y,u,True);self.assertTrue(m['supported']);self.assertEqual(m['val_maxfa'],0);self.assertGreater(t,0)
 def test_cross_axis_exclusion(self):
  x=np.arange(60.).reshape(10,6);idx=np.array([2,4,5]);a,b,c=context_basis(x,idx,1,True);x[:,0]=9999;x[:,1]=8888;d,e,f=context_basis(x,idx,1,True);self.assertTrue(np.array_equal(a,d));self.assertTrue(np.array_equal(b,e));self.assertTrue(np.array_equal(c,f))
if __name__=='__main__':unittest.main()
