import torch
import pytest
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
from ziwago.research.latent_stats_revision import LatentStatsRevision
def test_bound_retraction_matches_exact_refit():
    g=torch.Generator().manual_seed(7);q=torch.randint(0,5,(8,32),generator=g).float();c=q/36.;l=torch.where(q>0,torch.ones_like(q)*.5,torch.zeros_like(q))
    a=SparseLatencyArchive(c,l,36);r=LatentStatsRevision(a,[str(i) for i in range(8)],[i%3 for i in range(8)],3)
    r.revise(add=tuple((i,r.receipt(i)) for i in range(8)),expected_sha256=r.sha256())
    h=r.sha256()
    with pytest.raises(ValueError):r.revise(retract=((1,"wrong"),),expected_sha256=h)
    assert r.sha256()==h
    w=r.revise(retract=((1,r.receipt(1)),),expected_sha256=h)
    c,z=a.restore();x=torch.cat((c,z,torch.ones(8,1)),1).double();y=torch.nn.functional.one_hot(torch.arange(8)%3,3).double();keep=torch.arange(8)!=1
    ref=torch.linalg.solve(x[keep].T@x[keep]+.1*torch.eye(x.shape[1],dtype=torch.float64),x[keep].T@y[keep]).float()
    assert torch.allclose(w,ref,atol=1e-7,rtol=0.)
    with pytest.raises(ValueError):r.revise(add=((1,r.receipt(1)),),expected_sha256=r.sha256())
