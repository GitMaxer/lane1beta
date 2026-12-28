import torch
from ziwago.research.diagonal_restored_ridge import DiagonalRestoredRidge
from ziwago.research.diagonal_ridge_certificate import certify

def test_actual_matrix_gap_and_certified_raw_winners():
    g=torch.Generator().manual_seed(123);x=torch.randn(20,12,generator=g).double();y=torch.randn(20,4,generator=g).double();q=torch.randn(15,12,generator=g).double()
    exact=q@torch.linalg.solve(x.T@x+.1*torch.eye(12,dtype=torch.float64),x.T@y)
    admitted=0
    for rank in (3,6,12):
        m=DiagonalRestoredRidge(12,4,rank)
        for a,b in zip(x,y):m.observe(a,b)
        loss=x.T@x-m.b.T@m.b
        assert torch.linalg.eigvalsh(loss).max()<=m.total_shrink+1e-8
        repaired=loss-torch.diag(m.residual())
        assert torch.linalg.eigvalsh(repaired).abs().max()<=m.total_shrink+1e-8
        for mode in ("restored","truncated"):
            r,p=certify(m,q,mode)
            for i,z in enumerate(r):
                c=z["winner"];delta=(p[i,c]-p[i])-(exact[i,c]-exact[i])
                assert float(delta.abs().max())<=z["max_error_bound"]+1e-8
                if z["certified"]:
                    admitted+=1;assert exact[i].argmax()==c
    assert admitted>0
