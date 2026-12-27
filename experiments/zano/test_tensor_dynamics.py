import unittest
import torch
import tensor_dynamics as td
from metabolic_wiring import step
from graph_chemistry import occupancy
from adaptive_dynamics import receptor_availability, memory_step

def t(x): return torch.tensor(x,dtype=torch.float64)

class Tests(unittest.TestCase):
    def test_metabolic_parity(self):
        x=t([[.1,.2],[.7,.3]]); e=t([[.9,.8],[.4,.6]])
        w=t([[0,2],[-1,0]]); d=t([[1,0],[0,1]])
        y,z=td.metabolic_step(x,e,w,d,1,t(20),t(.01),t(.02))
        for i in range(2):
            a,b=step(x[i].tolist(),e[i].tolist(),w.tolist(),d[i].tolist(),1)
            torch.testing.assert_close(y[i],t(a))
            torch.testing.assert_close(z[i],t(b))
    def test_receptor(self):
        torch.testing.assert_close(td.receptor(t([.2,.3]),t([1,2]),t(.3),t(.2),5),t([occupancy(.2,1,.3,.2,5),occupancy(.3,2,.3,.2,5)]))
    def test_availability(self):
        torch.testing.assert_close(td.availability(t([.2,.3]),t([.4,.5]),t(.1),t(.01),5),t([receptor_availability(.2,.4,.1,.01,5),receptor_availability(.3,.5,.1,.01,5)]))
    def test_traces(self):
        x=t([[[.1,.2,.3]]]); taus=t([5,50,500])
        torch.testing.assert_close(td.traces(x,t([[1]]),taus,10),t([[memory_step((.1,.2,.3),1,(5,50,500),10)]]))
    def test_zero_rate(self):
        torch.testing.assert_close(td.receptor(t([.4]),t([1]),t(0),t(0),10),t([.4]))
    def test_cuda(self):
        if not torch.cuda.is_available(): self.skipTest("CUDA unavailable")
        x=t([[.1,.2]]).cuda(); w=t([[0,1],[1,0]]).cuda()
        args=(x,x,w,x,1,t(20).cuda(),t(.01).cuda(),t(.02).cuda())
        gpu=td.metabolic_step(*args)
        cpu=td.metabolic_step(*(v.cpu() if isinstance(v,torch.Tensor) else v for v in args))
        for a,b in zip(gpu,cpu): torch.testing.assert_close(a.cpu(),b)
