import unittest,torch
from phase_projected_credit import orthogonal_direction
class PhaseTest(unittest.TestCase):
 def test_no_witness(self):
  x=torch.tensor([3.,4.]);d,c=orthogonal_direction(x,torch.empty(0,2));self.assertTrue(torch.allclose(d,torch.tensor([.6,.8],dtype=torch.float64)));self.assertEqual(c['rank'],0)
 def test_orthogonal_constraint(self):
  x=torch.tensor([1.,2.,3.]);w=torch.tensor([[1.,0.,0.],[2.,0.,0.]]);d,c=orthogonal_direction(x,w);self.assertEqual(c['rank'],1);self.assertLess(float((w.double()@d).abs().max()),1e-12);self.assertAlmostEqual(c['effective_norm'],13**.5)
 def test_completely_blocked(self):
  d,c=orthogonal_direction(torch.tensor([1.,0.]),torch.tensor([[2.,0.]]));self.assertIsNone(d);self.assertTrue(c['excluded'])
 def test_random_span(self):
  g=torch.Generator().manual_seed(410);n=516;x=torch.randn(n,generator=g);w=torch.randn(2,n,generator=g);d,c=orthogonal_direction(x,w);self.assertLess(float((w.double()@d).abs().max()),1e-11);self.assertLessEqual(c['effective_norm'],float(x.double().norm())+1e-10)
 def test_invalid_span(self):
  with self.assertRaises(ValueError):orthogonal_direction(torch.ones(2),torch.ones(1,3))
if __name__=='__main__':unittest.main()
