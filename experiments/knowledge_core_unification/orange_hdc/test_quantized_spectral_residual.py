import unittest,torch
from quantized_spectral_residual import build,decode,evaluate,MODES
class QuantizedSpectral(unittest.TestCase):
 def test_bound_and_certified_winner(self):
    g=torch.Generator().manual_seed(7);C=torch.randn(4,517,generator=g,dtype=torch.float64)
    for mode in MODES:
        m=build(C,mode);r=decode(m);self.assertEqual(r.shape,(2,517))
        for _ in range(8):
            b=torch.randn(517,generator=g,dtype=torch.float64);h=torch.randn(4,generator=g,dtype=torch.float64);d=b+h@C
            q,e,z=evaluate(b,h,m,r);self.assertTrue(bool(((q-d).abs()<=e).all()))
            if z['certified']:self.assertEqual(z['winner'],int(d.argmax()))
 def test_zero_and_packed(self):
    C=torch.zeros(4,257,dtype=torch.float64);m=build(C,'int4_block');self.assertEqual(sum(q.numel()for q in m['chunks']),258);self.assertFalse(bool(decode(m).any()))
