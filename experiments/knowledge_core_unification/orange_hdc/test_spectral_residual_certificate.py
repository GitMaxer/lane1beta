import unittest,torch
from spectral_residual_certificate import evaluate
class SpectralCert(unittest.TestCase):
 def test_bound_and_winner(self):
    g=torch.Generator().manual_seed(7);C=torch.randn(4,100,generator=g,dtype=torch.float64)
    for _ in range(10):
        b=torch.randn(100,generator=g,dtype=torch.float64);h=torch.randn(4,generator=g,dtype=torch.float64);d=b+h@C
        for k in (1,2,3,4):
            q,z=evaluate(b,h,C,k);self.assertLessEqual(float((q-d).abs().max()),z['error_bound'])
            if z['certified']:self.assertEqual(z['winner'],int(d.argmax()))
