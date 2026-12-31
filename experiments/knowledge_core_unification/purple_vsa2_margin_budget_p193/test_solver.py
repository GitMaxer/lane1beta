import torch
from experiments.knowledge_core_unification.purple_vsa2_margin_budget_p193.solver import Budget

def test_budget_preserves_floor_and_never_increases_norm():
    g=torch.Generator().manual_seed(193)
    for _ in range(10):
        x=torch.randn(3,5,generator=g,dtype=torch.float64);feature=torch.randn(5,generator=g,dtype=torch.float64);e=torch.randn(7,generator=g,dtype=torch.float64);solver=Budget(x,[1,2,3],0,7);slack=torch.tensor([.1,.2,.3],dtype=torch.float64);gain=.1
        for budget in (torch.zeros_like(slack),slack):
            lam,ratio,feasible,_,_=solver.project_budget(feature,e,gain,budget);assert feasible and 0<=ratio<=1
            delta=torch.outer(feature,e)*gain+sum(torch.outer(a,b)*v for a,b,v in zip(solver.X,solver.D,lam));actual=torch.einsum('id,dc,ic->i',solver.X,delta,solver.D);assert (actual+budget>=-1e-7).all();assert delta.norm()<=torch.outer(feature,e).norm()*gain+1e-7
