import unittest
import torch
from sparse_mesh import SparseMesh
class Tests(unittest.TestCase):
    def test_parity(self):
        g=torch.Generator().manual_seed(42)
        n=32; p=torch.randint(n,(200,),generator=g); q=torch.randint(n,(200,),generator=g); d=torch.randint(1,5,(200,),generator=g); w=torch.randn(200,generator=g,dtype=torch.float64)
        h=torch.randn(4,3,n,generator=g,dtype=w.dtype)
        ref=torch.zeros_like(h[0])
        for i in range(len(w)): ref[:,q[i]]+=w[i]*h[d[i]-1,:,p[i]]
        torch.testing.assert_close(SparseMesh(n,p,q,d,w).deliver(h),ref)
    def test_delay(self):
        m=SparseMesh(2,torch.tensor([0]),torch.tensor([1]),torch.tensor([2]),torch.tensor([3.]))
        torch.testing.assert_close(m.deliver(torch.tensor([[[9.,0.]],[[2.,0.]]])),torch.tensor([[0.,6.]]))
    def test_empty(self):
        i=torch.empty(0,dtype=torch.long)
        torch.testing.assert_close(SparseMesh(2,i,i,i,torch.empty(0)).deliver(torch.ones(1,1,2)),torch.zeros(1,2))
    def test_invalid(self):
        with self.assertRaises(ValueError): SparseMesh(2,torch.tensor([0]),torch.tensor([1]),torch.tensor([0]),torch.tensor([1.]))
