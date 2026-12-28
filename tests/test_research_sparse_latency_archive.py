import torch
import pytest
from ziwago.research.native_count_latency_archive import native_count_latency,decode_latency
from ziwago.research.sparse_latency_archive import SparseLatencyArchive
def test_exact_conditional_latency_archive():
    g=torch.Generator().manual_seed(7);s=(torch.rand(60,64,generator=g)<.02).float();c,l=native_count_latency(s);a=SparseLatencyArchive(c[None],l[None],60)
    x,y=a.restore();assert torch.equal(x[0],c) and torch.equal(y[0],decode_latency(l,60))
    a.payload=a.payload+b"\x00"
    with pytest.raises(ValueError):a.restore()
