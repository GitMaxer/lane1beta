import unittest,torch
from conditioning import conditioner,transform,unit
class TestConditioning(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(4);self.U=torch.stack([unit(torch.rand(24))for _ in range(3)],dim=1);self.mu=self.U.mean(1);self.T=conditioner(self.U)
  self.x=torch.zeros(64);self.x[24:48]=.9*self.U[:,0];self.x[48]=.3
 def test_bounded_spectrum(self):
  s=torch.linalg.eigvalsh(self.T.double());self.assertGreaterEqual(float(s.min()),.179);self.assertLessEqual(float(s.max()),1.000001)
 def test_tangent_rank(self):
  self.assertEqual(torch.linalg.matrix_rank(self.T@self.U).item(),3)
 def test_no_touch_other_blocks(self):
  for m in ('raw','center','half','ridge'):
   y=transform(self.x,'giver',self.mu,self.T,m);self.assertTrue(torch.equal(y[:24],self.x[:24]));self.assertTrue(torch.equal(y[48:],self.x[48:]));self.assertAlmostEqual(float(y.norm()),float(self.x.norm()),places=6)
 def test_determinism(self):self.assertTrue(torch.equal(self.T,conditioner(self.U)))
 def test_raw_identity(self):self.assertIs(transform(self.x,'giver',self.mu,self.T,'raw'),self.x)
 def test_degenerate_center(self):
  with self.assertRaises(ValueError):transform(self.x,'giver',self.U[:,0],self.T,'center')
