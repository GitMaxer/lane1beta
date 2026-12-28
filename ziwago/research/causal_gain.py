"""Research-only scale-adaptive event input, no learned labels/future."""
from __future__ import annotations
import torch

class CausalGain:
    def __init__(self,width,*,per_channel=True):
        if type(width) is not int or width<1 or type(per_channel) is not bool:raise ValueError("invalid causal gain geometry")
        self.width=width;self.per_channel=per_channel
        self.maximum=torch.zeros(width if per_channel else 1,dtype=torch.float64)
    @torch.no_grad()
    def step(self,x):
        if (tuple(x.shape)!=(self.width,) or x.device.type!="cpu" or x.dtype!=torch.float32
                or not bool(torch.isfinite(x).all()) or bool((x<0).any())):raise ValueError("finite nonnegative source required")
        p=x.double();v=p if self.per_channel else p.max().reshape(1)
        m=torch.maximum(self.maximum,v)
        ratio=torch.where(m>0,p/m.clamp_min(torch.finfo(torch.float64).tiny),torch.zeros_like(p))
        # Fixed bound and 1/256 quantization. No data labels or selected
        # target; quantization can alias patterns and suppress tiny inputs.
        out=(torch.round(ratio*256.)/512.).float()
        self.maximum=m
        return out

@torch.no_grad()
def normalize_stream(stream,mode):
    if stream.ndim!=2:raise ValueError("invalid stream")
    if mode=="raw":return stream.clone()
    if mode not in ("global","channel"):raise ValueError("unknown gain mode")
    bank=CausalGain(stream.shape[1],per_channel=mode=="channel")
    return torch.stack([bank.step(x) for x in stream])
