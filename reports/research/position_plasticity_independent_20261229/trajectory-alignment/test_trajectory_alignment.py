import unittest
import torch
from trajectory_alignment import rebuild,recode,shapley,components_margin,distance
class AlignmentTests(unittest.TestCase):
 def obs(self,seed,onset=False,fresh=True):
  g=torch.Generator().manual_seed(seed);return dict(field=torch.randn(4,4,64,generator=g),pop=torch.rand(4,256,generator=g),prior=torch.randn(64,generator=g),E=torch.randn(256,256,generator=g)*.04,T=torch.randn(256,128,generator=g)*.04,onset=onset,fresh=fresh,rate_scale=.25)
 def test_eventless_zero(self):self.assertTrue(torch.equal(recode(self.obs(1,fresh=False)),torch.zeros(516)))
 def test_unit_blocks(self):
  x=recode(self.obs(1));self.assertEqual(x.shape,(516,));self.assertTrue(torch.isfinite(x).all())
  for lo,hi in [(0,64),(64,128),(128,384),(384,512)]:self.assertAlmostEqual(float(x[lo:hi].norm()),1.,places=5)
 def test_onset_prior_ignored(self):
  a=self.obs(1,onset=True);b=dict(a,prior=torch.ones(64)*10);self.assertTrue(torch.equal(recode(a),recode(b)))
 def test_shapley_sum(self):
  a=self.obs(1);b=self.obs(2);v=torch.randn(516,generator=torch.Generator().manual_seed(7));r=shapley(a,b,v);self.assertAlmostEqual(sum(r['contributions'].values()),float((recode(b)-recode(a)).double()@v.double()),places=5);self.assertEqual(len(r['all_margins']),16)
 def test_block_margin(self):
  a=recode(self.obs(1));b=recode(self.obs(2));v=torch.ones(516);self.assertAlmostEqual(sum(components_margin(b-a,v).values()),float((b-a).double()@v.double()),places=8)
 def test_distance_shape(self):self.assertFalse(distance(torch.zeros(3),torch.zeros(4))['same']);self.assertIsNone(distance(torch.zeros(3),torch.zeros(3))['cos'])
if __name__=='__main__':unittest.main()
