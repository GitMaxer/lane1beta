import unittest,torch
from component_apical import apical,HALF
class TestApical(unittest.TestCase):
 def test_equal_norm_cues(self):
    g=torch.Generator().manual_seed(7);f=torch.randn(5,4,HALF,generator=g);perm=torch.randperm(HALF,generator=g)
    a=[apical(f,k,perm) for k in ('static','temporal','permuted_temporal')]
    self.assertTrue(all(v[1].all() for v in a))
    for x,_ in a:self.assertTrue(torch.allclose((x+70).norm(dim=1),torch.full((5,),30.),atol=1e-5))
    self.assertFalse(torch.equal(a[0][0],a[1][0]))
 def test_zero_refusal(self):
    f=torch.zeros(1,4,HALF);a,q=apical(f,'temporal',torch.arange(HALF))
    self.assertFalse(q.any());self.assertTrue(torch.equal(a,torch.full((1,HALF),-70.)))
 def test_reversal_temporal_sign(self):
    f=torch.arange(4,dtype=torch.float32)[None,:,None].expand(1,4,HALF)
    a,_=apical(f,'temporal',torch.arange(HALF));b,_=apical(f.flip(1),'temporal',torch.arange(HALF))
    self.assertTrue(torch.allclose(a+70.,-(b+70.),atol=1e-5))
if __name__=='__main__':unittest.main()
