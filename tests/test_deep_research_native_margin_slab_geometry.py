import torch
import pytest
from tools.probes.deep_research.native_margin_slab_geometry import direction_intervals,project_binding_conflicts

def test_full_vocab_slab_bounds_match_brute_force_mixed_roles():
    torch.manual_seed(631)
    scores=torch.randn(8,19,dtype=torch.float64)
    y=torch.tensor([0,2,18,8,18,5,4,0]);eos=18
    rival=scores.clone();rival[torch.arange(8),y]=-torch.inf;rival[:,eos]=-torch.inf
    gap=scores[torch.arange(8),y]-rival.max(dim=1).values
    cf=torch.minimum(gap,torch.full_like(gap,.1))
    rf=torch.minimum(torch.where(y==eos,gap,scores[torch.arange(8),y]-scores[:,eos]),torch.full_like(gap,.1))
    coeff={0:.3,4:-.15,18:-.2}
    lower,upper=direction_intervals(scores,y,eos,cf,rf,coeff)
    for i,t in enumerate(y.tolist()):
        lo=-float("inf");hi=float("inf")
        for c in range(19):
            if c==t:continue
            floor=rf[i] if t==eos or c==eos else cf[i]
            slack=max(0.,float(scores[i,t]-scores[i,c]-floor))
            delta=coeff.get(t,0.)-coeff.get(c,0.)
            if delta>0:lo=max(lo,-slack/delta)
            if delta<0:hi=min(hi,slack/-delta)
        assert lower[i]==pytest.approx(lo)
        assert upper[i]==pytest.approx(hi)

def test_only_actual_binding_conflict_row_removed_not_full_trace_span():
    X=torch.tensor([[1.,0.,0.],[0.,1.,0.]],dtype=torch.float64)
    x=torch.tensor([1.,2.,1.],dtype=X.dtype)
    reference=torch.tensor([0.,0.,1.],dtype=X.dtype)
    lo=torch.tensor([-1.,-10.],dtype=X.dtype);hi=torch.tensor([0.,10.],dtype=X.dtype)
    d,p=project_binding_conflicts(X,x,lo,hi,reference)
    assert p["binding_rows"]==1 and p["rank"]==1
    assert float(x@d)>float(x@reference)
    assert d.norm()<=reference.norm()+1e-9
    assert torch.all(X@d>=lo-1e-10) and torch.all(X@d<=hi+1e-10)

def test_finite_slack_backtracking_preserves_feasibility_and_budget():
    X=torch.tensor([[1.,0.,0.]],dtype=torch.float64)
    x=torch.tensor([1.,1.,0.],dtype=X.dtype)
    reference=torch.tensor([0.,1.,0.],dtype=X.dtype)
    lo=torch.tensor([-.2]);hi=torch.tensor([.1])
    d,p=project_binding_conflicts(X,x,lo,hi,reference)
    assert float(X@d)<=float(hi)+1e-10 and p["scale"]<1.
    assert d.norm()<=reference.norm()+1e-9

def test_infeasible_reference_fails_closed():
    X=torch.eye(2,dtype=torch.float64)
    with pytest.raises(ValueError,match="reference not certified"):
        project_binding_conflicts(X,torch.ones(2),torch.zeros(2),torch.zeros(2),torch.ones(2))
