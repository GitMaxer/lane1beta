import torch
import pytest
from ziwago.research.onebit_replay import OneBitReplay
def test_exact_two_level_and_constant_group():
    x=torch.zeros(4,64);x[:,0:16]=1.;x[:,32:]=3.
    a=OneBitReplay(x);assert torch.equal(a.restore(a.source_sha256,a.archive_sha256),x)
    assert a.report()["packed_payload_bytes"]<a.report()["original_bytes"]
    with pytest.raises(ValueError):a.restore("0"*64,a.archive_sha256)
    a.bits[0,0,0]^=1
    with pytest.raises(ValueError):a.restore(a.source_sha256,a.archive_sha256)
def test_finite_approximation_preserves_shape():
    x=torch.randn(9,64,generator=torch.Generator().manual_seed(7));a=OneBitReplay(x);y=a.restore(a.source_sha256,a.archive_sha256)
    assert y.shape==x.shape and torch.isfinite(y).all() and (x-y).square().mean()<x.square().mean()
