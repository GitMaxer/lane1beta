import torch
from .solver import Solver

def test_old_margins_and_norm():
    X=torch.tensor([[1.,0.],[1.,1.]]);s=Solver(X,[0,1],2,3);x=torch.tensor([1.,.2]);e=torch.tensor([-.2,-.3,1.]);l,r,f,m,b=s.project(x,e,1.);assert f and b<0 and m>=-1e-7 and 0<=r<=1
    G=torch.outer(x.double(),e.double())+sum(float(v)*torch.outer(u,d) for v,u,d in zip(l,s.X,s.D));assert torch.all((s.X@G*s.D).sum(1)>=-1e-7);assert G.norm()<=torch.outer(x,e).norm()+1e-7

def test_already_safe():
    s=Solver(torch.tensor([[1.,0.]]),[0],1,2);l,r,f,m,b=s.project(torch.tensor([1.,0.]),torch.tensor([1.,-1.]),1.);assert f and r==1 and float(l[0])==0
