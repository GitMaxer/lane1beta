import torch
import pytest
from ziwago.research.native_slow_current import NativeSlowCurrent

def test_bounded_causal_slow_path_and_silent_input_memory():
    for mode in ("lmu","ema","instant"):
        a=NativeSlowCurrent(8,16,rank=3,order=4,window=16,seed=8,gain=2,mode=mode)
        b=NativeSlowCurrent(8,16,rank=3,order=4,window=16,seed=8,gain=2,mode=mode)
        x=torch.arange(8,dtype=torch.float32)/8
        assert torch.equal(a.step(x),b.step(x))
        c=a.step(torch.zeros(8));assert torch.equal(c,b.step(torch.zeros(8)))
        assert c.abs().max()<=2 and (c.abs().max()>0)==(mode!="instant")
        assert a.report()["state_bytes"]==48
        with pytest.raises(ValueError):a.step(torch.full((8,),float("nan")))
