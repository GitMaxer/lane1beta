import torch
from tensor_engine import Engine
from sparse_mesh import SparseMesh
from tensor_diffusion import Diffusion

def run():
    torch.set_num_threads(1)
    means={}
    for c,m in [(False,False),(True,False),(False,True),(True,True)]:
        x=torch.zeros(1,2,dtype=torch.float64)
        mesh=SparseMesh(2,torch.tensor([0,1]),torch.tensor([1,0]),torch.tensor([3,5]),x.new_tensor([2.,.4]))
        e=Engine(mesh,Diffusion(2,[(0,1,.1)],dtype=x.dtype),x,c,m)
        y=torch.stack([e.tick(x.new_tensor([[float(t<50),0.]])) for t in range(1000)])
        assert torch.isfinite(y).all() and ((y>=0)&(y<=1)).all()
        assert (y[:3,0,1]==0).all() and y[3,0,1]>0
        means[c,m]=y.mean().item()
        print(c,m,means[c,m],e.energy.mean().item())
    print('interaction',means[True,True]-means[True,False]-means[False,True]+means[False,False])
if __name__=='__main__': run()
