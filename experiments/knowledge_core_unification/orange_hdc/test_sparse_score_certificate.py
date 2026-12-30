import unittest,torch
from sparse_score_certificate import build,certified_score
class SparseCertificate(unittest.TestCase):
 def test_no_false_certificate_and_ties(self):
    g=torch.Generator().manual_seed(7);R=torch.randn(4,128,dtype=torch.float64,generator=g)
    for K in (0,8,32,128):
        m=build(R,K)
        for _ in range(10):
            b=torch.randn(128,dtype=torch.float64,generator=g);c=torch.randn(4,dtype=torch.float64,generator=g)
            out,z=certified_score(b,c,m);dense=b+c@R
            self.assertLessEqual(float((out-dense).abs().max()),z['tail_bound'])
            if z['certified']:self.assertEqual(z['winner'],int(dense.argmax()))
    z=certified_score(torch.zeros(128,dtype=torch.float64),torch.zeros(4,dtype=torch.float64),build(R,0))[1]
    self.assertFalse(z['certified'])
 def test_selected_margin_and_stable_index(self):
    R=torch.tensor([[2.,2.,.01]],dtype=torch.float64)
    m=build(R,1);self.assertEqual(m['ids'].tolist(),[0])
    z=certified_score(torch.tensor([10.,0.,0.],dtype=torch.float64),torch.tensor([1.],dtype=torch.float64),m)[1]
    self.assertTrue(z['certified'])
