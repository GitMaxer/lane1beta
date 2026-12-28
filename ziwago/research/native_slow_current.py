"""Research-only compact causal slow state injected through native soma current.

Fixed input/output maps; LMU ZOH or EMA bank, matched instantaneous control.
No task labels, future input, or native parameter changes in the state update.
"""
from __future__ import annotations
import math
import torch
from .legendre_memory import LegendreMemory

class NativeSlowCurrent:
    def __init__(self,width,neurons,*,rank=4,order=4,window=36.,gain=1.,seed=1,mode="lmu"):
        if (type(width) is not int or type(neurons) is not int or type(rank) is not int or type(order) is not int
            or not 1<=rank<=width or neurons<1 or order<1 or order>16 or not math.isfinite(window) or window<=0
            or not math.isfinite(gain) or not 0<=gain<=8 or mode not in ("lmu","ema","instant")):
            raise ValueError("invalid bounded slow path")
        g=torch.Generator().manual_seed(seed)
        self.input_map=torch.linalg.qr(torch.randn(width,rank,generator=g)).Q.T.contiguous()
        r=torch.randn(neurons,rank*order,generator=g);self.output_map=(r/r.norm(dim=1,keepdim=True)).contiguous()
        self.rank=rank;self.order=order;self.width=width;self.neurons=neurons;self.gain=float(gain);self.mode=mode
        self.memory=LegendreMemory(rank,window,order) if mode=="lmu" else None
        self.state=torch.zeros(order,rank);tau=torch.exp(torch.linspace(math.log(max(1.,window/8)),math.log(window),order))
        self.alpha=torch.exp(-1/tau)[:,None]
    @torch.no_grad()
    def step(self,x):
        if x.shape!=(self.width,) or x.dtype!=torch.float32 or x.device.type!="cpu" or not bool(torch.isfinite(x).all()):raise ValueError("invalid observed input")
        u=torch.tanh(self.input_map@x)
        if self.mode=="lmu":self.state=self.memory.step(u)
        elif self.mode=="ema":self.state=self.alpha*self.state+(1-self.alpha)*u[None,:]
        else:self.state=u[None,:].expand(self.order,-1).clone()
        if not bool(torch.isfinite(self.state).all()):raise ValueError("nonfinite slow memory")
        return (self.gain*torch.tanh(self.output_map@self.state.flatten())).reshape(1,-1)
    def report(self):
        return dict(state_bytes=self.state.numel()*4,input_output_bytes=(self.input_map.numel()+self.output_map.numel())*4,
            dynamics_bytes=(self.memory.a.numel()+self.memory.b.numel())*4 if self.memory else self.alpha.numel()*4,mode=self.mode,gain=self.gain)
