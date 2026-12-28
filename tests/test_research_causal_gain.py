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
