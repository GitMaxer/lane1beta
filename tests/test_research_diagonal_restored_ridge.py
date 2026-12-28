import pytest
import torch
from ziwago.research.diagonal_restored_ridge import DiagonalRestoredRidge

def test_diagonal_repair_woodbury_matches_dense_and_exact_full():
    g=torch.Generator().manual_seed(7);x=torch.randn(17,9,generator=g).double();y=torch.randn(17,3,generator=g).double()
    for rank in (3,9):
        m=DiagonalRestoredRidge(9,3,rank)
        for a,b in zip(x,y):m.observe(a,b)
        assert torch.allclose(m.diagonal,x.square().sum(0))
        assert torch.allclose(m.cross,x.T@y)
        for mode in ("restored","truncated","diagonal"):
            cov=m.b.T@m.b if mode!="diagonal" else torch.diag(m.diagonal)
            if mode=="restored":cov+=torch.diag(m.residual())
            if mode=="restored":assert torch.allclose(cov.diag(),m.diagonal)
            expected=torch.linalg.solve(cov+.1*torch.eye(9,dtype=torch.float64),x.T@y)
            assert torch.allclose(m.solve(mode),expected,atol=1e-9,rtol=1e-9)
        if rank==9:assert torch.allclose(m.solve(),torch.linalg.solve(x.T@x+.1*torch.eye(9,dtype=torch.float64),x.T@y))
    assert m.report()["deletion_supported"] is False

def test_reject_invalid_observation_before_mutation():
    m=DiagonalRestoredRidge(3,2,2)
    for x,y in ((torch.zeros(2),torch.zeros(2)),(torch.tensor([1.,float("nan"),2.]),torch.zeros(2))):
        with pytest.raises(ValueError):m.observe(x,y)
        assert m.n==0 and not m.diagonal.any()
    with pytest.raises(ValueError):m.solve()
