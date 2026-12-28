"""Orthogonal residual basis math on explicit bipolar patterns."""
import torch,pytest
from ziwago.research.cam_ca3_subspace import append_basis

def test_independent_and_dependent_basis():
    Q=torch.empty(8,0,dtype=torch.float64)
    x=torch.tensor([1,-1,1,-1,1,-1,1,-1],dtype=torch.float32)
    y=torch.tensor([1,1,-1,-1,1,1,-1,-1],dtype=torch.float32)
    Q,q,_=append_basis(Q,x,3);assert q is not None
    Q,q,_=append_basis(Q,y,3);assert q is not None
    Q,q,_=append_basis(Q,x,3);assert q is None and Q.shape==(8,2)
    P=Q@Q.T;assert torch.allclose(P@x.double(),x.double(),atol=1e-10,rtol=0.)
    assert torch.allclose(P@P,P,atol=1e-10,rtol=0.)

def test_rank_limit():
    Q=torch.empty(8,0,dtype=torch.float64);x=torch.tensor([1,-1]*4,dtype=torch.float32);y=torch.tensor([1,1,-1,-1]*2,dtype=torch.float32)
    Q,_,_=append_basis(Q,x,1);Q2,q,_=append_basis(Q,y,1);assert q is None and Q2 is Q
    with pytest.raises(ValueError):append_basis(Q,torch.zeros(8),2)
