import torch
from ziwago.research.hybrid_resource_state import HybridResourceState
def test_exact_switch_on_native_reset_receipt():
    m=torch.ones(8,8,dtype=torch.bool);u=torch.full(m.shape,.4)
    h=HybridResourceState(u,m,.01);assert h.mode=="packed"
    ix=torch.tensor([0,8]);n=m.clone();n.flatten()[0]=False;u.flatten()[ix]=1.
    h.rebind(m,n,ix);assert h.mode=="dense" and torch.equal(h.materialize(n),u)
    h.step(torch.zeros(8),1.,1.,n);r=1.-__import__('math').exp(-1/500.);u.mul_(1-r).add_(r).clamp_(.05,1.)
    assert torch.equal(h.materialize(n),u)

def test_one_way_uniform_then_continues_dense():
    from ziwago.research.hybrid_resource_state import OneWayResourceState
    m=torch.ones(8,8,dtype=torch.bool);u=torch.ones(8,8);h=OneWayResourceState(u,m,.01)
    assert h.mode=="packed";h.step(torch.full((8,),.3),1.,1.,m)
    n=m.clone();n.flatten()[0]=False;h.rebind(m,n,torch.tensor([0,8]))
    assert h.mode=="dense"
    h.rebind(n,m,torch.tensor([0]))
    assert h.mode=="dense" and h.materialize(m)[0,0]==1
