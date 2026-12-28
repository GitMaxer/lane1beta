"""Research-only bounded binary-power idle advance for a detached memory.

Does not skip native owner clocks, neurons, chemistry, or hippocampal ticks.
"""
from __future__ import annotations
import torch
from ziwago.research.legendre_memory import LegendreMemory

class IdleLegendre:
    def __init__(self,width,window,order=8,max_idle=4095):
        if type(max_idle) is not int or not 1<=max_idle<=65535:raise ValueError("invalid bounded idle span")
        base=LegendreMemory(width,window,order);self.a=base.a.double();self.b=base.b.double();self.state=base.state.double()
        self.width=width;self.max_idle=max_idle;self.powers=[self.a]
        for _ in range(1,max_idle.bit_length()):self.powers.append(self.powers[-1]@self.powers[-1])
        self.transitions=0;self.logical_ticks=0
    @torch.no_grad()
    def idle(self,k):
        if type(k) is not int or not 0<=k<=self.max_idle:raise ValueError("idle span out of bounds")
        self.logical_ticks+=k
        for bit,a in enumerate(self.powers):
            if k&(1<<bit):
                self.state=a@self.state;self.transitions+=1
        return self.state
    @torch.no_grad()
    def step(self,x):
        if x.shape!=(self.width,) or x.dtype!=torch.float32 or x.device.type!="cpu" or not bool(torch.isfinite(x).all()):raise ValueError("invalid actual event input")
        self.state=self.a@self.state+self.b*x.double()[None,:];self.transitions+=1;self.logical_ticks+=1
        return self.state
    def report(self):
        return dict(logical_ticks=self.logical_ticks,executed_state_transitions=self.transitions,
            power_cache_tensor_bytes=sum(x.numel()*x.element_size() for x in self.powers),state_tensor_bytes=self.state.numel()*self.state.element_size(),
            cache_matrix_products=len(self.powers)-1)
