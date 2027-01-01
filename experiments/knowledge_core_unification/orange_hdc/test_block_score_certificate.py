import unittest,torch
from block_score_certificate import build,search
class BlockCertificate(unittest.TestCase):
 def test_enclosure_certification(self):
    g=torch.Generator().manual_seed(7);R=torch.randn(4,193,generator=g,dtype=torch.float64)
    for width in (8,64,256):
        e=build(R,width)
        for _ in range(5):
            c=torch.randn(4,generator=g,dtype=torch.float64);b=torch.randn(193,generator=g,dtype=torch.float64);d=b+c@R
            z=search(b,c,e,lambda i:R[:,i],budget=193,batch=17,check_dense=d)
            self.assertTrue(z['certified']);self.assertEqual(z['winner'],int(d.argmax()))
 def test_tied_and_budget_refusal(self):
    R=torch.zeros(3,10,dtype=torch.float64);x=torch.zeros(10,dtype=torch.float64);c=torch.ones(3,dtype=torch.float64)
    z=search(x,c,build(R,3),lambda i:R[:,i],budget=4,batch=2,check_dense=x)
    self.assertFalse(z['certified']);self.assertEqual(z['fetched'],4)
