import unittest,torch
from component_temporal_rotation import tangent,ANGLE_CAP
class RotationTests(unittest.TestCase):
 def test_local_norm_matched(self):
    g=torch.Generator().manual_seed(7);x=torch.randn(3,2,64,generator=g);p=torch.randn(3,2,64,generator=g);a=torch.randn(3,2,64,generator=g)
    modes=[tangent(x,p,a,k) for k in ('identity','relative','static','permuted')]
    for y,ad,ang in modes:
        self.assertTrue(torch.allclose(y.norm(dim=-1),x.norm(dim=-1),atol=2e-6))
        self.assertTrue(torch.equal(ang,modes[0][2]));self.assertTrue((ang<=ANGLE_CAP).all())
    self.assertFalse(torch.equal(modes[1][0],modes[3][0]))
 def test_zeros_stay_zero(self):
    x=torch.zeros(1,2,64);p=torch.ones_like(x)
    y,ad,_=tangent(x,p,p,'relative');self.assertFalse(ad.any());self.assertTrue(torch.equal(y,x))
 def test_zone_independence(self):
    x=torch.randn(1,2,64);p=torch.randn_like(x);a=torch.randn_like(x)
    y,_,_=tangent(x,p,a,'relative');p[:,1].zero_();z,_,_=tangent(x,p,a,'relative')
    self.assertTrue(torch.equal(y[:,0],z[:,0]))
if __name__=='__main__':unittest.main()
