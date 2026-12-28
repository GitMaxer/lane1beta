import torch
import pytest
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
from ziwago.research.latent_code_gram import LatentCodeGram
from ziwago.research.latent_dual_revision import LatentDualRevision
def test_direct_mixed_code_gram_and_retraction():
    g=torch.Generator().manual_seed(7);n,d=12,64
    counts=torch.randint(0,6,(n,d),generator=g).float()/8;lat=torch.where(counts>0,torch.randint(1,7,(n,d),generator=g),0).float()/8
    a=SparseLatencyArchive(counts,lat,8);z=LatentCodeGram(a,chunk=3)
    c,l=a.restore();x=torch.cat((c,l,torch.ones(n,1)),1).double()
    left=[5,2,7];right=[1,3,7,9]
    assert torch.allclose(z.gram(left,right,pair_budget_bytes=32),x[left]@x[right].T,atol=2e-14,rtol=0.)
    with pytest.raises(ValueError):LatentCodeGram(a,max_index_bytes=1)
    q=LatentDualRevision(a,list(range(n)),[i%3 for i in range(n)],3,chunk=3,gram_index=z)
    q.revise(add=tuple((i,q.receipt(i)) for i in range(10)),expected_sha256=q.sha256())
    q.revise(retract=((3,q.receipt(3)),),expected_sha256=q.sha256())
    ix=list(q.active)
    assert torch.allclose(q.k,x[ix]@x[ix].T,atol=1e-12,rtol=0.)
    z.rows.setflags(write=True);z.rows[0]^=1
    with pytest.raises(ValueError):z.gram(left,right)
