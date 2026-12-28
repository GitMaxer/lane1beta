import torch
import pytest
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
from ziwago.research.latent_grouped_reader import gather_rows
from ziwago.research.latent_dual_revision import LatentDualRevision
from ziwago.research.latent_code_gram import LatentCodeGram
def test_grouped_native_rows_and_exact_transaction():
    g=torch.Generator().manual_seed(7);n,d=12,64
    counts=torch.randint(0,6,(n,d),generator=g).float()/8;lat=torch.where(counts>0,torch.randint(1,7,(n,d),generator=g),0).float()/8
    a=SparseLatencyArchive(counts,lat,8);ix=[7,0,9,3]
    c,l=gather_rows(a,ix,expected_sha256=a.archive_sha256)
    rc,rl=a.restore();assert torch.equal(c,rc[ix]) and torch.equal(l,rl[ix])
    with pytest.raises(ValueError):gather_rows(a,[1,1],expected_sha256=a.archive_sha256)
    with pytest.raises(ValueError):gather_rows(a,ix,expected_sha256="0"*64)
    with pytest.raises(ValueError):gather_rows(a,ix,expected_sha256=a.archive_sha256,max_bytes=1)
    z=LatentCodeGram(a);sources=list(range(n));labels=[i%3 for i in range(n)]
    p=LatentDualRevision(a,sources,labels,3,chunk=3,gram_index=z)
    q=LatentDualRevision(a,sources,labels,3,chunk=3,gram_index=z,grouped_reader=True)
    for op,inds in (("add",range(6)),("add",range(6,12)),("retract",(1,4,8))):
        x=p.revise(**{op:tuple((i,p.receipt(i)) for i in inds)},expected_sha256=p.sha256())
        y=q.revise(**{op:tuple((i,q.receipt(i)) for i in inds)},expected_sha256=q.sha256())
        assert torch.equal(x,y)
    assert q.decode_calls<p.decode_calls
