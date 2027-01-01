import unittest,numpy as np,torch
from .target import target_step,full_margin_step,score_projection,measure,norm_delta
class Test(unittest.TestCase):
 def test_target(self):
  W=torch.zeros((3,4),dtype=torch.float32);W[0,0]=1;W[1,2]=.4;old=np.array([[1,0,0]],np.float32);x=np.array([0,1,0],np.float32)
  out,r,step=target_step(W,x,old,1,W,2.)
  self.assertEqual(r['status'],'admitted_fit_candidate');self.assertEqual(int((x@out.numpy()).argmax()),1);self.assertGreaterEqual(r['after'],.02);np.testing.assert_array_equal(old@W.numpy(),old@out.numpy());np.testing.assert_array_equal(W[:,[0,2,3]],out[:,[0,2,3]])
 def test_collision(self):
  W=torch.eye(3,dtype=torch.float32);old=np.array([[1,0,0]],np.float32);out,r,s=target_step(W,old[0],old,1,W,10.);self.assertIsNone(out);self.assertEqual(r['status'],'unreachable_old_span')
 def test_budget(self):
  W=torch.zeros((3,4),dtype=torch.float32);W[1,0]=1;old=np.array([[1,0,0]],np.float32);out,r,s=target_step(W,np.array([0,1,0],np.float32),old,1,W,.1);self.assertIsNone(out);self.assertEqual(r['status'],'budget_refused')
 def test_full_margin_with_cap(self):
  W=torch.zeros((3,4),dtype=torch.float32);W[1,0]=1;old=np.array([[1,0,0]],np.float32);x=np.array([0,1,0],np.float32)
  out,r,_=target_step(W,x,old,1,W,.8);self.assertIsNone(out)
  out,r,_=full_margin_step(W,x,old,1,W,.8);self.assertEqual(r['status'],'admitted_fit_candidate');self.assertEqual(r['active_columns'],[0,1]);self.assertLess(r['delta_norm'],.8);np.testing.assert_array_equal(old@out.numpy(),old@W.numpy())
 def test_score_projection(self):
  s=np.array([1.,0.,-.5]);d=score_projection(s,1,.02);np.testing.assert_allclose(s+d,[.49,.51,-.5],atol=1e-12)
 def test_already(self):
  W=torch.eye(3,dtype=torch.float32);old=np.array([[1,0,0]],np.float32);out,r,s=target_step(W,np.array([0,1,0],np.float32),old,1,W,1.);self.assertEqual(r['status'],'already_margin');self.assertEqual(norm_delta(out,W),0)
if __name__=='__main__':unittest.main()
