import numpy as np,torch
import pytest
from experiments.knowledge_core_unification.purple_vsa2_global_margin_credit_p250.solver import Solver

def test_full_margin_and_dense_oracle():
    opt=pytest.importorskip("scipy.optimize");minimize,LinearConstraint=opt.minimize,opt.LinearConstraint
    rng=np.random.default_rng(42)
    for _ in range(12):
        X=torch.tensor(rng.normal(size=(3,4)),dtype=torch.double);W=torch.tensor(rng.normal(size=(4,6)),dtype=torch.double);x=torch.tensor(rng.normal(size=4),dtype=torch.double);e=torch.tensor(rng.normal(size=6),dtype=torch.double)
        targets=[0,1,2];s=Solver(X,targets,6,max_active=32,iterations=2048);before=s.score_panel(W);floor=s.margins(before);plan=s.project(W,x,e,.2);assert plan.feasible
        prior=W.clone();s.apply(W,x,e,.2,plan);after=s.margins(s.score_panel(W));assert (after>=floor-1e-7).all()
        d0=(torch.outer(x,e)*.2).numpy().reshape(-1);A=[];lower=[]
        for i,t in enumerate(targets):
            for r in range(6):
                if t==r:continue
                d=np.zeros((4,6));d[:,t]=X[i];d[:,r]=-X[i];A.append(d.reshape(-1));lower.append(float(floor[i]-before[i,t]+before[i,r]))
        A=np.stack(A);lo=np.array(lower);ref=minimize(lambda d:.5*np.sum((d-d0)**2),np.zeros_like(d0),jac=lambda d:d-d0,constraints=[LinearConstraint(A,lo,np.inf)],method='SLSQP',options={'ftol':1e-12,'maxiter':500})
        assert ref.success;delta=(W-prior).numpy().reshape(-1);assert np.linalg.norm(delta-ref.x)<1e-5
        assert np.linalg.norm(delta)<=np.linalg.norm(d0)+1e-7
def test_changing_rival_not_only_eos():
    X=torch.tensor([[1.,0.]],dtype=torch.double);W=torch.tensor([[3.,0.,2.8,2.7],[0.,0.,0.,0.]],dtype=torch.double);x=X[0];e=torch.tensor([-1.,0.,0.,1.],dtype=torch.double);s=Solver(X,[0],4)
    floor=s.margins(s.score_panel(W));p=s.project(W,x,e,1.);assert p.feasible and (0,3) in p.pairs;s.apply(W,x,e,1.,p);assert (s.margins(s.score_panel(W))>=floor-1e-8).all()
