import unittest,torch
from benchmark_parity_continual_readout import encode,case
class SharedParity(unittest.TestCase):
 def test_disjoint_typed_routes_and_reject_unqualified(self):
    g=torch.Generator().manual_seed(9);M=torch.randn(64,256,generator=g,dtype=torch.float64);u=torch.randn(12,64,generator=g,dtype=torch.float64);mask=torch.ones(256,dtype=torch.float64)
    a=encode(M,u,'invariant','parity_route',mask);b=encode(M,u,'oriented','parity_route',mask)
    self.assertTrue(torch.equal(a@b.T,torch.zeros(12,12,dtype=torch.float64)))
    with self.assertRaises(ValueError):encode(M,u,'unknown','parity_route',mask)
 def test_tiny_shared_readout_exact_protection(self):
    M=torch.randn(64,256,generator=torch.Generator().manual_seed(7),dtype=torch.float64)
    r=case(M,8,.95,9)['modes']['parity_route'];self.assertTrue(r['held_A_exact']);self.assertTrue(r['even_rows_exact']);self.assertEqual(r['A_retained'],r['previous_A'])
