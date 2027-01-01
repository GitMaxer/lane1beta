import unittest,torch
from block_score_certificate import build,search
from fast_block_score_certificate import top_candidates,search_fast
class FastBlock(unittest.TestCase):
 def test_deterministic_ties_and_equivalence(self):
    a=torch.tensor([1.,2.,2.,2.,0.],dtype=torch.float64);self.assertEqual(top_candidates(a,2).tolist(),[1,2])
    g=torch.Generator().manual_seed(7);R=torch.randn(4,193,generator=g,dtype=torch.float64);env=build(R,16)
    for _ in range(10):
        c=torch.randn(4,generator=g,dtype=torch.float64);b=torch.randn(193,generator=g,dtype=torch.float64);d=b+c@R
        s=search(b,c,env,lambda i:R[:,i],budget=193,batch=17,check_dense=d)
        f=search_fast(b,c,env,lambda i:R[:,i],budget=193,batch=17,check_dense=d)
        self.assertEqual((s['certified'],s['winner'],s['fetched']),(f['certified'],f['winner'],f['fetched']))
