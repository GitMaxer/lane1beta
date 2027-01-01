import unittest
import numpy as np
from residual import candidate
class TestResidual(unittest.TestCase):
 def test_safe_extra_stop(self):
  Q=np.array([[1.,0.],[0.,1.]]);S=np.array([[1.,0.],[0.,1.]]);y=np.array([0,1]);z=np.array([.5,1.]);x=z.copy();e=np.array([-.5,.5])
  r=candidate(S,Q,y,z,x,np.empty((0,2)),e,1.,own=1,n_onset=1)
  self.assertAlmostEqual(r["alpha"],.75);self.assertAlmostEqual(r["own_STOP_add_gain"],.75);self.assertLess(r["max_ONSET_margin_error"],1e-10)
 def test_own_negative_progress_blocks(self):
  Q=np.array([[1.,0.],[0.,-1.]]);S=np.array([[1.,0.],[0.,1.]]);y=np.array([0,1]);z=np.array([.5,1.]);e=np.array([-.5,.5])
  r=candidate(S,Q,y,z,z,np.empty((0,2)),e,1.,own=1,n_onset=1);self.assertEqual(r["alpha"],0.)
 def test_teacher_witness(self):
  Q=np.array([[1.,0.,0.],[0.,0.,1.]]);S=np.array([[1.,0.],[0.,1.]]);z=np.array([.5,1.,2.]);e=np.array([-.5,.5]);teacher=np.array([[0.,1.,0.]])
  r=candidate(S,Q,np.array([0,1]),z,z,teacher,e,1.,own=1,n_onset=1)
  self.assertAlmostEqual(r["q"][1],.25);self.assertAlmostEqual(r["q"][2],2.)
if __name__=="__main__":unittest.main()
