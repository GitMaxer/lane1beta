import math
import torch
import pytest
from ziwago.research.sparse_eligibility_receipt import SparseEligibilityReceipt
def test_variable_clock_sparse_exact_and_reset():
    g=torch.Generator().manual_seed(7);s=SparseEligibilityReceipt(32);e=torch.zeros(32,dtype=torch.float64);initial=torch.randn(32,generator=g,dtype=torch.float64);f=initial.clone()
    for i in range(120):
        rho=math.exp(-(.01+(i%7)*.001));r=torch.rand(32,generator=g)<.05;b=torch.randn(32,generator=g,dtype=torch.float64)*(torch.rand(32,generator=g)<.08);a=(~r).double()*rho
        e=a*e+b;f=a*f+b;s.add(a,b,rho)
        assert torch.allclose(s.endpoint(),e,atol=2e-14,rtol=0.)
    assert torch.allclose(s.materialize_receipt(),e,atol=2e-14,rtol=0.)
    assert torch.allclose(s.materialize_receipt(initial),f,atol=2e-14,rtol=0.)
    with pytest.raises(ValueError):s.add(torch.ones(32,dtype=torch.float64),b,.9)
