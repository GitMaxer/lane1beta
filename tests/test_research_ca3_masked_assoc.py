import torch
from ziwago.research.ca3_masked_assoc import masked_ridge
def test_masked_ridge_zero_diagonal_and_bound():
    x=torch.tensor([[1.,-1.,1.],[-1.,1.,1.],[1.,1.,-1.]])
    y=x.roll(1,dims=1);w=masked_ridge(x,y,.01)
    assert w.diag().count_nonzero()==0 and w.abs().max()<=1
    assert torch.equal((x@w.T)>0,y>0)
