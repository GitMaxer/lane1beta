import torch,pytest
from ziwago.research.causal_gain import CausalGain,normalize_stream

def test_constant_channel_scale_invariance_and_global_control():
    x=torch.tensor([[0.,2.],[1.,4.],[2.,1.],[1.,0.]],dtype=torch.float32)
    y=x*torch.tensor([.9,1.1])
    assert torch.equal(normalize_stream(x,"channel"),normalize_stream(y,"channel"))
    assert not torch.equal(normalize_stream(x,"global"),normalize_stream(y,"global"))

def test_causal_prefix_no_future_and_invalid_unchanged():
    x=torch.tensor([[0.,2.],[1.,4.],[2.,1.]])
    assert torch.equal(normalize_stream(x[:2],"channel"),normalize_stream(x,"channel")[:2])
    bank=CausalGain(2);old=bank.maximum.clone()
    with pytest.raises(ValueError):bank.step(torch.tensor([-1.,0.]))
    assert torch.equal(old,bank.maximum)

def test_leaky_peak_adapts_and_constant_gain_invariant():
    x=torch.tensor([[2.,4.]]+[[.5,1.]]*20)
    gain=torch.tensor([.9,1.1])
    for mode in ("channel_fast","channel_slow"):
        assert torch.equal(normalize_stream(x,mode),normalize_stream(x*gain,mode))
    y=x.clone();y[1:]*=gain
    fast=normalize_stream(y,"channel_fast")
    assert torch.equal(fast[-1],normalize_stream(x,"channel_fast")[-1])
    assert not torch.equal(normalize_stream(y,"channel")[-1],normalize_stream(x,"channel")[-1])
