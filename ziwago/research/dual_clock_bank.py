"""Experimental causal mixed physical/event-clock memory.

No clock suppression in native owner; only this detached trace state has
event-clock channels. Same dynamic tensor width as native LaplaceBank.
Empty input does not imply physics is idle.
"""
from __future__ import annotations
import torch

class DualClockBank:
    def __init__(self,width,alphas,event_scales=(1,3,5,7)):
        if (type(width) is not int or width<1 or tuple(alphas.shape)!=(8,1,1)
                or alphas.dtype!=torch.float32 or alphas.device.type!="cpu"
                or not bool(torch.isfinite(alphas).all()) or not bool(((alphas>0)&(alphas<1)).all())
                or len(set(event_scales))!=len(event_scales)
                or any(type(i) is not int or not 0<=i<8 for i in event_scales)):
            raise ValueError("invalid native-scale clock configuration")
        self.width=width;self.alphas=alphas.clone();self.event_scales=tuple(event_scales)
        self.state=torch.zeros(8,1,width,dtype=torch.float32)
    @torch.no_grad()
    def step(self,x):
        if (tuple(x.shape)!=(self.width,) or x.dtype!=torch.float32 or x.device.type!="cpu"
                or not bool(torch.isfinite(x).all())):raise ValueError("invalid native EC input")
        old=self.state
        candidate=self.alphas*old+x[None,None,:]
        # All event channels use the proven local nonzero input predicate.
        # No advance if silent; physical channels still decay every tick.
        if not bool(torch.count_nonzero(x)) and self.event_scales:
            candidate[list(self.event_scales)]=old[list(self.event_scales)]
        if not bool(torch.isfinite(candidate).all()):raise ValueError("trace overflow")
        self.state=candidate
        return candidate
    def state_bytes(self):
        return self.state.numel()*self.state.element_size()
