import unittest
import numpy as np
import continual

class ContinualTests(unittest.TestCase):
 def test_actual_rank_one_grad(self):
  X=np.array([[.4,-.7],[.3,.2]],dtype=np.float64);W=np.arange(12,dtype=float).reshape(2,2,3)/20.;target=2
  y=continual.grad(X,W,target)
  for i in range(2):
   p=np.exp(X[i]@W[i]);p/=p.sum();e=-p;e[target]+=1.
   self.assertTrue(np.allclose(y[i],np.outer(X[i],e),atol=1e-14,rtol=0.))
 def test_common_dose(self):
  X=np.array([[.4,-.7],[.3,.2]],dtype=np.float64);W=np.arange(12,dtype=float).reshape(2,2,3)/20.;g=continual.grad(X,W,2)*.1
  norms=np.linalg.norm(g.reshape(2,-1),axis=1);dose=min(.035,float(norms.min()));post=W+g*(dose/norms)[:,None,None];actual=np.linalg.norm((post-W).reshape(2,-1),axis=1)
  self.assertLess(float(np.max(np.abs(actual-dose))),1e-14);self.assertLessEqual(float(np.max(actual-norms)),1e-14)
 def test_retention_tracks_identity_not_total(self):
  variants=len(continual.VARIANTS);labels=np.array([0,1,2,3]);before=np.repeat([[0,0,1,3]],variants,axis=0);after=np.repeat([[1,1,2,1]],variants,axis=0)
  p={'A':{s:np.array([0,1])for s in ('fit','held_seen','held_combo')},'B':{s:np.array([2,3])for s in ('fit','held_seen','held_combo')}}
  out=continual.retention(before,after,labels,'A','B',p)['adaptive']['held_combo'];self.assertEqual(out['old_prior_correct'],1);self.assertEqual(out['old_after_correct'],1);self.assertEqual(out['old_retained_same'],0);self.assertEqual(out['old_lost'],1);self.assertEqual(out['old_newly_correct'],1)
if __name__=='__main__':unittest.main(verbosity=2)
