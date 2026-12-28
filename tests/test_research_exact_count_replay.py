import torch
import pytest
from ziwago.research.exact_count_replay import ExactCountReplay
def test_exact_count_rate_bitplanes_and_zero():
    x=torch.randint(0,19,(21,64),generator=torch.Generator().manual_seed(7)).float()/60.;x[:,32:]=0
    a=ExactCountReplay(x,60);assert torch.equal(a.restore(a.source_sha256,a.archive_sha256),x)
    y,read=a.restore_slice(4,9,a.source_sha256,a.archive_sha256);assert torch.equal(y,x[4:9]) and read<a.report()["packed_payload_bytes"]
    assert a.report()["group_bit_widths"]==[5,0] and a.report()["packed_payload_bytes"]<x.numel()*4
    with pytest.raises(ValueError):ExactCountReplay(x+.00001,60)
    with pytest.raises(ValueError):a.restore("0"*64,a.archive_sha256)
    a.payload=a.payload[:-1]+bytes([a.payload[-1]^1])
    with pytest.raises(ValueError):a.restore(a.source_sha256,a.archive_sha256)
