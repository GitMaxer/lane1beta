import unittest,torch
from alpha_contrast import project,propose
class Alpha(unittest.TestCase):
 def test_exact_tonic_null(self):
  g=torch.Generator().manual_seed(7);n=torch.rand(8,7,generator=g)+.1;v=torch.rand(8,7,generator=g);q=project(v,n);self.assertLess(float((q*n).sum(-1).abs().max()),1e-6)
 def test_same_bound_and_permuted_null(self):
  g=torch.Generator().manual_seed(11);a=torch.rand((8,7),generator=g)+.5;shape=(3,8,8,7);tonic=torch.rand(shape,generator=g)+.2;branch=tonic+torch.randn(shape,generator=g)*.01;pred=torch.rand(shape[:-1],generator=g);spike=(pred>.65).float();values,info=propose(dict(pred=pred,spike=spike,branch=branch,tonic=tonic),a,42);self.assertTrue(torch.equal(values['stock'],a));self.assertGreater(info['contrast_null']['norm'],0.)
  for k in ('plain','contrast_null','permuted_null'):
   self.assertAlmostEqual(info[k]['norm'],info['plain']['norm'],places=6);self.assertTrue((values[k]>=.1).all());self.assertTrue((values[k]<=2.5).all())
  for k in ('contrast_null','permuted_null'):self.assertLess(info[k]['tonic_fit_projection_l2'],1e-6)
 def test_zero_signal_refuses_new_norm(self):
  alpha=torch.ones(8,7);b=torch.ones(2,8,8,7);p=torch.full((2,8,8),.7);v,r=propose(dict(pred=p,spike=p,branch=b,tonic=b),alpha,7);self.assertTrue(all(torch.equal(u,alpha) for u in v.values()))
if __name__=='__main__':unittest.main()
