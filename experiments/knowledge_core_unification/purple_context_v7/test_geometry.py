import unittest,torch
import geometry as g
class TestContrast(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(7);self.u=g.unit(torch.rand(24));self.v=g.unit(torch.rand(24));self.mu=(self.u+self.v)/2
  self.a=torch.zeros(64);self.a[24:48]=.9*self.u;self.a[48]=.3
  self.b=self.a.clone();self.b[24:48]=.9*self.v
 def test_binary_antipodes(self):
  a=g.contrast(self.a,'giver',self.mu,'center');b=g.contrast(self.b,'giver',self.mu,'center')
  self.assertTrue(torch.allclose(a[24:48],-b[24:48],atol=2e-6,rtol=0.))
 def test_raw_no_change(self):self.assertIs(g.contrast(self.a,'giver',self.mu,'raw'),self.a)
 def test_norm_preserved(self):
  for m in ('center','sham'):
   a=g.contrast(self.a,'giver',self.mu,m)
   self.assertAlmostEqual(float(a.norm()),float(self.a.norm()),places=6)
   self.assertTrue(torch.equal(a[:24],self.a[:24]));self.assertTrue(torch.equal(a[48:],self.a[48:]))
 def test_sham_angle(self):
  a=g.contrast(self.a,'giver',self.mu,'center');b=g.contrast(self.a,'giver',self.mu,'sham')
  self.assertAlmostEqual(float(g.unit(a[24:48])@self.u),float(g.unit(b[24:48])@self.u),places=6)
  self.assertFalse(torch.allclose(a,b))
 def test_degenerate_context(self):
  with self.assertRaises(ValueError):g.contrast(self.a,'giver',self.u,'center')
 def test_receiver_opposite_block(self):
  q=torch.zeros(64);q[:24]=.9*self.u;q[48]=.3
  z=g.contrast(q,'receiver',self.mu,'center');self.assertTrue(torch.equal(z[24:],q[24:]));self.assertFalse(torch.equal(z[:24],q[:24]))
