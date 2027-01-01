import unittest,torch
from benchmark_onset_parity_capacity import features,clustered,WIDTHS
class ParityCapacity(unittest.TestCase):
 def test_fixed_width_pair_geometry(self):
    z=torch.randn(20,256,generator=torch.Generator().manual_seed(7),dtype=torch.float64)
    for w in WIDTHS:
        a,b=features(z,w),features(-z,w);self.assertEqual(a.shape,(20,256));self.assertLess(float((a.norm(dim=1)-1).abs().max()),1e-12)
        exp=1. if w==0 else -1. if w==256 else 0.
        self.assertLess(float(((a*b).sum(1)-exp).abs().max()),1e-12)
 def test_cluster_prototypes(self):
    p=clustered(64,.97,torch.Generator().manual_seed(9),torch.float64);self.assertEqual(p.shape,(64,64));self.assertLess(float((p.norm(dim=1)-1).abs().max()),1e-12)
