import unittest,torch
from .directed_role_geometry import RoleNet,batch,loss
class TestDirected(unittest.TestCase):
    def test_padding_and_signed_role_loss(self):
        torch.manual_seed(7);m=RoleNet(9)
        x,mask=batch([(1,2,3),(1,2,3,4)],{1:2,2:3,3:4,4:5})
        p,z,a=m(x,mask)
        self.assertEqual(p.shape,(2,2,256));self.assertEqual(z.shape,(2,2,64));self.assertTrue(torch.equal(a[0,3],torch.zeros(2)))
        target=torch.randn(2,2,256);self.assertLess(float(loss(target,target)),float(loss(target.flip(1),target)))
