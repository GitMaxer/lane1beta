import unittest,torch
from benchmark_onset_factorial import enc,ideal,MODES,task
class FactorialKernel(unittest.TestCase):
 def test_parity_and_kernel_endpoints(self):
    z=torch.randn(20,256,generator=torch.Generator().manual_seed(7),dtype=torch.float64)
    a=enc(z);b=enc(-z)
    for k in ('raw_square','absolute_linear','centered_square','centered_absolute'):
        self.assertTrue(torch.equal(a[k],b[k]));self.assertAlmostEqual(ideal(-1)[k],1.)
    for k in ('signed_linear','signed_square'):
        self.assertTrue(torch.equal(a[k],-b[k]));self.assertAlmostEqual(ideal(-1)[k],-1.)
    for k in MODES:
        self.assertAlmostEqual(ideal(1)[k],1.);self.assertLess(float((a[k].norm(dim=1)-1).abs().max()),1e-12)
    self.assertAlmostEqual(ideal(0)['signed_square'],0.)
 def test_paired_task_cannot_leak_sign(self):
    z=torch.randn(64,256,generator=torch.Generator().manual_seed(2),dtype=torch.float64)
    rows=task(z,3,16)
    for r in rows:
        self.assertTrue(r['feature_norm_max_error']<1e-12)
        if r['mode'] in ('raw_square','absolute_linear','centered_square','centered_absolute'):
            self.assertEqual(r['oriented']['correct'],0)
        if r['mode'] in ('signed_linear','signed_square'):
            self.assertEqual(r['invariant']['correct'],0)
