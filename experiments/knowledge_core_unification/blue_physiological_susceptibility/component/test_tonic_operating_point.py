import unittest,copy,torch
from ziwago.core.dendrite import DendriticTree
from tonic_operating_point import partial_drive,apply,sim
class OperatingPoint(unittest.TestCase):
 def test_exact_existing_center_endpoints(self):
  g=torch.Generator().manual_seed(7);t=DendriticTree(8,16,n_branch=7,seed=701);c=copy.deepcopy(t);c.center_basal_drive=True;x=torch.randn(1,16,generator=g)*.2;s=torch.zeros(1,8);ap=-50.+torch.randn(1,8,generator=g);a=t.step(x,s,apical_potential=ap);b=c.step(x,s,apical_potential=ap);self.assertTrue(torch.equal(partial_drive(t,ap,0),a));torch.testing.assert_close(partial_drive(t,ap,1),b,rtol=0,atol=1e-6)
  for f in (.1,.5,.75):self.assertTrue((partial_drive(t,ap,f)<=a).all());self.assertTrue((partial_drive(t,ap,f)>=b).all())
 def test_conditionally_matched_controls(self):
  r=torch.rand(3,8)+1.;p=r*.25;perm=torch.randperm(8)
  for mode in ('partial','proportional','permuted'):
   y=apply(r,p,perm,mode);self.assertTrue((y>=0).all());torch.testing.assert_close(y.sum(-1),p.sum(-1))
 def test_unqualified_increase_refused(self):
  r=torch.ones(3,8)
  with self.assertRaises(ValueError):apply(r,r+1,torch.arange(8),'partial')
 def test_zero_fraction_all_arms_exact(self):
  import numpy as np
  x=np.random.default_rng(42).normal(0,.08,(2,8,128)).astype(np.float32);x[1,:4]=x[0,:4];x[1,4:]=x[0,4:][::-1].copy();_,a=sim(x,15799,1.5,0.,'stock',0)
  for mode in ('partial','proportional','permuted'):
   _,b=sim(x,15799,1.5,0.,mode,0);self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
if __name__=='__main__':unittest.main()
