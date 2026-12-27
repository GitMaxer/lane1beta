import unittest
import torch
from tensor_diffusion import Diffusion
from graph_chemistry import diffuse
class Tests(unittest.TestCase):
    def test_parity(self):
        edges=[(0,1,.2),(2,3,.4),(1,2,.3),(0,3,.1)]
        x=torch.tensor([[1.,0.,2.,0.],[0.,3.,0.,1.]],dtype=torch.float64)
        y=Diffusion(4,edges,dtype=x.dtype).step(x,3)
        ref=torch.tensor([diffuse(row.tolist(),edges,3) for row in x],dtype=x.dtype)
        torch.testing.assert_close(y,ref)
    def test_mass(self):
        x=torch.rand(4,8,dtype=torch.float64)
        m=Diffusion(8,[(i,i+1,.2) for i in range(7)],dtype=x.dtype)
        y=x
        for _ in range(100): y=m.step(y,10)
        torch.testing.assert_close(y.sum(1),x.sum(1))
        self.assertTrue((y>=0).all())
    def test_zero(self):
        x=torch.rand(2,3)
        torch.testing.assert_close(Diffusion(3,[(0,1,1)]).step(x,0),x)
    def test_duplicate(self):
        with self.assertRaises(ValueError): Diffusion(2,[(0,1,1),(1,0,1)])
