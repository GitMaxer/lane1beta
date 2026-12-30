import unittest
import torch
from temporal_role_cue import bind,cue
class RoleCue(unittest.TestCase):
 def test_exact_inverse_and_role_geometry(self):
    g=torch.Generator().manual_seed(17201);x=torch.randn(64,generator=g);y=torch.randn(64,generator=g);x[0]=0.;x[1]=-0.
    for seed in(17201,17203):
     for i in range(16):
      z=bind(x,i,seed);self.assertTrue(torch.equal(bind(z,i,seed).view(torch.int32),x.view(torch.int32)));self.assertEqual(float(z.norm()),float(x.norm()));self.assertAlmostEqual(float(z@bind(y,i,seed)),float(x@y),places=5)
     self.assertTrue(torch.equal(bind(x,0).view(torch.int32),x.view(torch.int32)))
 def test_current_identity_and_duplicate_reject(self):
    x=torch.arange(1,65,dtype=torch.float32);f=lambda t:x
    self.assertTrue(torch.allclose(cue(((0,12,1.),),f),torch.nn.functional.normalize(x,dim=0)))
    with self.assertRaises((ValueError,RuntimeError)):cue(((0,12,1.),(0,12,.2)),f)
