import unittest
import torch
from tensor_engine import Engine
from sparse_mesh import SparseMesh
from tensor_diffusion import Diffusion

def make(chemistry=True,metabolism=True):
    x=torch.zeros(1,2,dtype=torch.float64)
    mesh=SparseMesh(2,torch.tensor([0]),torch.tensor([1]),torch.tensor([3]),x.new_tensor([2.]))
    return Engine(mesh,Diffusion(2,[(0,1,.1)],dtype=x.dtype),x,chemistry,metabolism)

def run(engine,steps=200):
    return torch.stack([engine.tick(engine.x.new_tensor([[float(t<50),0.]])) for t in range(steps)])

class Tests(unittest.TestCase):
    def test_delay(self):
        y=run(make(),5)
        self.assertTrue((y[:3,0,1]==0).all())
        self.assertGreater(y[3,0,1].item(),0)
    def test_determinism(self):
        torch.testing.assert_close(run(make()),run(make()),rtol=0,atol=0)
    def test_chemistry(self):
        a,b=make(),make(chemistry=False)
        self.assertGreater((run(a)-run(b)).abs().max().item(),1e-8)
    def test_metabolism(self):
        a,b=make(),make(metabolism=False)
        self.assertGreater((run(a)-run(b)).abs().max().item(),1e-8)
        torch.testing.assert_close(b.energy,torch.ones_like(b.energy))
    def test_bounds(self):
        a=make(); run(a,1000)
        for x in (a.x,a.energy,a.field,a.bound,a.available,a.memory):
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(((x>=0)&(x<=1)).all())
        self.assertEqual(a.now,1000)
    def test_silence(self):
        a=make()
        for _ in range(20): a.tick(torch.zeros_like(a.x))
        self.assertEqual(a.x.count_nonzero().item(),0)
