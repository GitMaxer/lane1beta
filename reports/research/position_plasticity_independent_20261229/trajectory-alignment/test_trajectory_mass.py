import unittest
import torch
from trajectory_mass import field_from,shape5
from trajectory_alignment import recode
class MassTests(unittest.TestCase):
 def obs(self,seed):
  g=torch.Generator().manual_seed(seed);m=torch.rand(4,4,generator=g);f=torch.randn(4,4,64,generator=g);return dict(zone_mass=m,zone_afferents=f,field=field_from(m,f),pop=torch.rand(4,256,generator=g),prior=torch.randn(64,generator=g),E=torch.randn(256,256,generator=g)*.04,T=torch.randn(256,128,generator=g)*.04,onset=False,fresh=True,rate_scale=.25)
 def test_exact_four_frame(self):
  m=torch.rand(4,4);f=torch.randn(4,4,64);self.assertTrue(torch.equal(field_from(m,f),m[:,:,None]*f))
 def test_zero_mass(self):self.assertTrue(torch.equal(field_from(torch.zeros(4,4),torch.ones(4,4,64)),torch.zeros(4,4,64)))
 def test_nested_shapley(self):
  a,b=self.obs(1),self.obs(2);v=torch.randn(516);r=shape5(a,b,v);self.assertEqual(len(r['all_margins']),32);self.assertAlmostEqual(sum(r['contributions'].values()),float((recode(b)-recode(a)).double()@v.double()),places=5)
if __name__=='__main__':unittest.main()
