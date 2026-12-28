import pytest
import torch
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
from ziwago.research.latent_stats_revision import LatentStatsRevision
from ziwago.research.latent_dual_revision import LatentDualRevision
def test_dual_revision_add_retract_and_same_state_refusal():
    g=torch.Generator().manual_seed(7);n,d=12,64
    counts=torch.randint(0,6,(n,d),generator=g).float()/8;lat=torch.where(counts>0,torch.randint(1,7,(n,d),generator=g),0).float()/8
    a=SparseLatencyArchive(counts,lat,8);sources=list(range(n));labels=[i%3 for i in range(n)]
    p=LatentStatsRevision(a,sources,labels,3);q=LatentDualRevision(a,sources,labels,3,chunk=3)
    def change(add=(),retract=()):
        x=p.revise(add=tuple((i,p.receipt(i)) for i in add),retract=tuple((i,p.receipt(i)) for i in retract),expected_sha256=p.sha256())
        y=q.revise(add=tuple((i,q.receipt(i)) for i in add),retract=tuple((i,q.receipt(i)) for i in retract),expected_sha256=q.sha256())
        assert torch.allclose(x,y,atol=1e-6,rtol=0.)
    change(add=range(5));change(add=range(5,12));change(retract=(0,4,8))
    sha=q.sha256()
    with pytest.raises(ValueError):q.revise(add=((0,q.receipt(0)),),expected_sha256=sha)
    assert q.sha256()==sha and q.report()["gram_bytes"]==9*9*8
