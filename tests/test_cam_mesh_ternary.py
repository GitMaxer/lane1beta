"""Ternary packing and cumulative quantization invariant."""
import pytest,torch
from ziwago.research.cam_mesh_ternary import encode_ternary,decode_ternary,TernaryFrame

@pytest.mark.parametrize("feedback",[False,True])
def test_ternary_roundtrip_bound(feedback):
    x=torch.randn(11,13,generator=torch.Generator().manual_seed(7));x[3].zero_();x[8].zero_()
    f=encode_ternary(x,feedback=feedback);y=decode_ternary(f)
    assert len(f.data)==(x.numel()+3)//4
    assert y.shape==x.shape and not bool(y[3].any() or y[8].any())
    assert set(y.flatten().tolist())<={-f.scale,0.,f.scale}
    if feedback:assert float((x.double()-y.double()).cumsum(0).abs().max())<=.5*f.scale+1e-12

@pytest.mark.parametrize("frame",[TernaryFrame(1,1,1.,b"\x03"),TernaryFrame(1,1,1.,b"\x04"),TernaryFrame(1,1,0.,b"\x01"),TernaryFrame(1,1,1.,b""),TernaryFrame(0,1,1.,b"")])
def test_invalid_ternary(frame):
    with pytest.raises(ValueError):decode_ternary(frame)

def test_zero_credit():
    x=torch.zeros(3,5);assert torch.equal(decode_ternary(encode_ternary(x)),x)
