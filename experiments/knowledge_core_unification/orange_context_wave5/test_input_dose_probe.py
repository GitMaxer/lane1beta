import unittest,torch
from input_dose_probe import mix_at,DOSES
from proposal import mix_native
class DoseTest(unittest.TestCase):
 def test_exact_peer_angle(self):
  g=torch.Generator().manual_seed(416);x=torch.randn(64,generator=g);r=torch.randn(64,generator=g)
  for m in('off','context','sham'):
   a,k=mix_at(x,r,m,.125);b,j=mix_native(x,r,m);self.assertEqual(k,j);self.assertTrue(torch.equal(a,b))
 def test_norm_angle(self):
  g=torch.Generator().manual_seed(417);x=torch.randn(64,generator=g);r=torch.randn(64,generator=g)
  for angle in DOSES:
   for mode in('context','sham'):
    y,k=mix_at(x,r,mode,angle);self.assertTrue(k);self.assertAlmostEqual(float(y.norm()),float(x.norm()),places=5)
if __name__=='__main__':unittest.main()
