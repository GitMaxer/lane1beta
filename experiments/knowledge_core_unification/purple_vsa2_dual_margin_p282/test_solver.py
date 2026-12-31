import numpy as np
import torch
from scipy.optimize import minimize,LinearConstraint
from .solver import MixedSolver

def compare(seed):
 g=torch.Generator().manual_seed(seed);D=6;N=5;X=torch.randn((5,D),generator=g,dtype=torch.float64);X[3]=X[0]*.85+X[3]*.15;targets=[0,1,1,3,2];pair={4:4};W=torch.randn((D,N),generator=g,dtype=torch.float64);x=torch.randn(D,generator=g,dtype=torch.float64);e=torch.randn(N,generator=g,dtype=torch.float64);gain=.1;solver=MixedSolver(X,targets,N,paired=pair);s=solver.score_panel(W);floor=solver.margins(s);raw=(x[:,None]*e[None,:]*gain);constraints=[];bounds=[]
 for i,t in enumerate(targets):
  for r in ([pair[i]] if i in pair else [r for r in range(N) if r!=t]):
   m=torch.zeros_like(W);m[:,t]+=X[i];m[:,r]-=X[i];constraints.append(m.numpy().reshape(-1));bounds.append(float(floor[i]-(s[i,t]-s[i,r])))
 a=np.stack(constraints);b=np.array(bounds);rv=raw.numpy().reshape(-1)
 opt=minimize(lambda v:.5*np.sum((v-rv)**2),np.zeros_like(rv),jac=lambda v:v-rv,constraints=[LinearConstraint(a,b,np.inf)],method='SLSQP',options={'ftol':1e-11,'maxiter':300});assert opt.success,opt.message
 plan=solver.project(W,x,e,gain);assert plan.feasible,(seed,plan);z=W.clone();solver.apply(z,x,e,gain,plan);delta=(z-W).numpy().reshape(-1);assert np.min(a@delta-b)>=-1e-7;err=float(np.linalg.norm(delta-opt.x));assert err<2e-5,(seed,err);return dict(seed=seed,exact_delta_error=err,margin_min=float((solver.margins(solver.score_panel(z))-floor).min()),norm_ratio=plan.ratio,active=len(plan.pairs))
def test_random_exact_qp():
 torch.set_num_threads(1)
 for i in range(12):compare(3001+i)
def test_only_requested_pair():
 X=torch.tensor([[1.,0.]],dtype=torch.float64);W=torch.zeros((2,3),dtype=torch.float64);s=MixedSolver(X,[0],3,paired={0:1});x=X[0];e=torch.tensor([0.,-1.,2.],dtype=torch.float64);p=s.project(W,x,e,1.);assert p.feasible and p.ratio==1. and not p.pairs
