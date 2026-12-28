"""Fixed old-feature target gap affine cap."""
import pytest,torch
from ziwago.research.cam_historic_margin import exact_interval_cap,historical_gaps

def test_exact_protected_margin_cap():
    X=torch.tensor([[1.,0.],[0.,1.]])
    W=torch.tensor([[.3,0.,.1],[.4,.2,.1]])
    x=torch.tensor([1.,.5]);e=torch.tensor([-.2,.8,-.6])
    y=torch.tensor([0,0]);floor=torch.tensor([.1,.1])
    gaps=historical_gaps(X,W,y)
    a=exact_interval_cap(X,x,e,gaps,y,floor,1.)
    assert a==pytest.approx(.2,abs=1e-6)
    delta=historical_gaps(X,W+a*torch.outer(x,e),y)
    other=torch.arange(3)[None,:]!=y[:,None]
    assert bool(((delta>=floor[:,None]-1e-6)| ~other).all())
    assert bool(((historical_gaps(X,W+(a+.01)*torch.outer(x,e),y)<floor[:,None])&other).any())

def test_undermined_margin_zero_budget_and_unaffected():
    X=torch.tensor([[1.,0.]])
    x=torch.tensor([1.,0.]);e=torch.tensor([0.,1.]);y=torch.tensor([0])
    gaps=torch.tensor([[0.,.1]]);floor=torch.tensor([.1])
    assert exact_interval_cap(X,x,e,gaps,y,floor,.2)==0.
    assert exact_interval_cap(X,-x,e,gaps,y,floor,.2)==.2
