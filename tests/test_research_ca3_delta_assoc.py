import torch,pytest
from ziwago.research.ca3_delta_assoc import delta_assoc

def test_exact_projection_and_conflicting_rewrite_without_clipping():
    k=torch.tensor([1.,-1.]*4);v=torch.tensor([-1.,-1.,1.,1.]*2);w=torch.zeros(8,8)
    a=delta_assoc(w,k,v);assert torch.allclose(a@k,v,atol=1e-6,rtol=0)
    b=delta_assoc(a,k,-v);assert torch.allclose(b@k,-v,atol=1e-6,rtol=0)
    assert not b.diag().count_nonzero()
    assert torch.allclose(delta_assoc(a,k,v),a,atol=1e-7,rtol=0)

def test_fractional_eta_and_invalid_contract():
    k=torch.tensor([1.,-1.]*4);v=torch.ones(8);w=torch.zeros(8,8)
    assert torch.allclose(delta_assoc(w,k,v,eta=.25)@k,v*.25)
    w[0,0]=1
    with pytest.raises(ValueError):delta_assoc(w,k,v)
