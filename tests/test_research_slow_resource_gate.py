import torch
from ziwago.research.slow_resource_gate import SlowResourceGate
def test_slow_gate_causal_identity_bounds():
    p=torch.arange(32);a=SlowResourceGate(32,strength=2.);assert torch.equal(a.gain(p),torch.ones(64))
    v=torch.arange(32).float()/31.;a.observe(v);x=a.gain(p)
    assert x.min()>=.75 and x.max()<=1.25 and not torch.equal(x,torch.ones(64))
    b=SlowResourceGate(32,strength=0.);b.observe(v);assert torch.equal(b.gain(p),torch.ones(64))
