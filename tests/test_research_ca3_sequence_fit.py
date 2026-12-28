import torch
from ziwago.research.ca3_sequence_fit import masked_sequence_fit
from ziwago.research.ca3_masked_assoc import masked_ridge
def test_primal_matches_dual_small_native_shape():
    g=torch.Generator().manual_seed(7);x=torch.randn(31,8,generator=g);y=torch.randn(31,8,generator=g)
    a=masked_sequence_fit(x,y);b=masked_ridge(x,y);assert torch.allclose(a,b,atol=1e-6) and a.diag().count_nonzero()==0
