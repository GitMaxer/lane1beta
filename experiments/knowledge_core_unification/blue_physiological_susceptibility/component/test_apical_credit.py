import unittest,copy
import torch
from ziwago.core.dendrite import DendriticTree
from apical_credit import local_jacobian,propose
class Exposure(unittest.TestCase):
 def test_exact_native_derivative_away_from_branch_threshold(self):
  torch.set_num_threads(1);gen=torch.Generator().manual_seed(7);x=torch.randn(1,16,generator=gen)*.2;s=torch.zeros(1,8);ap=-50.+torch.randn(1,8,generator=gen)
  for center in (False,True):
   t=DendriticTree(8,16,n_branch=7,seed=701);t.center_basal_drive=center;initial=copy.deepcopy(t);value=t.step(x,s,apical_potential=ap);jac,dist,_=local_jacobian(t,x,ap);self.assertTrue((dist>1).all());eps=.05
   for k in range(7):
    p,m=copy.deepcopy(initial),copy.deepcopy(initial);p.w_apical_gate[:,k]+=eps;m.w_apical_gate[:,k]-=eps
    vp=p.step(x,s,apical_potential=ap);vm=m.step(x,s,apical_potential=ap);fd=(vp-vm)/(2*eps);torch.testing.assert_close(jac[:,:,k],fd,atol=2e-5,rtol=.05)
 def test_neutral_apical_has_zero_gate_jacobian(self):
  t=DendriticTree(4,8,n_branch=7,seed=17);x=torch.ones(1,8)*.1;a=torch.full((1,4),-70.);t.step(x,torch.zeros(1,4),apical_potential=a);d,_,_=local_jacobian(t,x,a);self.assertEqual(int(torch.count_nonzero(d)),0)
 def test_plateau_free_credit_no_false_native_plateau(self):
  g=torch.Generator().manual_seed(42);shape=(2,4,8);p=torch.full(shape,.6);s=torch.zeros(shape);j=torch.rand((*shape,7),generator=g)*.01;g0=torch.zeros(8,7);a={'pred':p,'spike':s,'jac':j,'distance':torch.ones_like(j),'plateau':torch.zeros_like(j)};gates,r=propose(a,g0,73);self.assertTrue(torch.equal(gates['plateau'],g0));self.assertGreater(r['delta_norm'],0);self.assertAlmostEqual(r['delta_norm'],r['sham_norm'],places=6);self.assertTrue((gates['jacobian']<=0).all());self.assertLessEqual(r['delta_norm'],.050001)
 def test_hard_ignition_near_abstains(self):
  shape=(1,2,4);j=torch.ones((*shape,7));a={'pred':torch.full(shape,.5),'spike':torch.zeros(shape),'jac':j,'distance':torch.zeros_like(j),'plateau':torch.zeros_like(j)};g=torch.zeros(4,7);u,r=propose(a,g,7);self.assertTrue(torch.equal(u['jacobian'],g));self.assertEqual(r['fit_exposure_count'],0)
if __name__=='__main__':unittest.main()
