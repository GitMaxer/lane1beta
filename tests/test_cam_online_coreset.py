import torch
from ziwago.research.cam_online_coreset import choose_victim

def test_online_union_formula_vs_explicit_gradient():
    g=torch.tensor([[2.,0.],[1.9,.1],[0.,2.],[-1.,0.]],dtype=torch.float64);K=g@g.T
    i,cost=choose_victim(K,(1,2,3,4));full=g.mean(0)*(len(g)-1)
    brute=[float((g[[j for j in range(len(g)) if j!=k]].sum(0)-full).square().sum()) for k in range(len(g))]
    assert torch.allclose(torch.tensor(cost),torch.tensor(brute),atol=1e-10,rtol=0.)
    assert i==min(range(len(g)),key=lambda k:(brute[k],k))
