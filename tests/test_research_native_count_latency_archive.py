import torch
import pytest
from ziwago.research.native_count_latency_archive import native_count_latency,NativeCountLatencyArchive,decode_latency
def test_exact_native_count_first_latency_features():
    g=torch.Generator().manual_seed(7);s=torch.rand(36,32,generator=g)<.05;s[:,0]=False;s[0,1]=True
    c,l=native_count_latency(s.float());first=torch.where(s.any(0),torch.exp(-s.to(torch.int64).argmax(0).float()/20.),torch.zeros(32))
    assert torch.equal(decode_latency(l,36),first)
    a=NativeCountLatencyArchive(c[None],l[None],36);cc,ff=a.restore()
    assert torch.equal(cc[0],c) and torch.equal(ff[0],first)
    with pytest.raises(ValueError):NativeCountLatencyArchive(c[None],torch.ones_like(l)[None],36)
