"""Research-only compact causal slow state and source-trained native drive decoder."""
from __future__ import annotations
import math
import torch
from .legendre_memory import LegendreMemory

class SlowPredictorState:
    def __init__(self,width,*,rank=4,order=4,window=36.,seed=1):
        if type(width) is not int or type(rank) is not int or not 1<=rank<=width:raise ValueError("invalid slow predictor width")
        g=torch.Generator().manual_seed(seed);self.projection=torch.linalg.qr(torch.randn(width,rank,generator=g)).Q.T.contiguous()
        self.memory=LegendreMemory(rank,window,order);self.width=width
    def before(self):
        return self.memory.state.flatten().clone()
    @torch.no_grad()
    def observe(self,x):
        if x.shape!=(self.width,) or x.dtype!=torch.float32 or x.device.type!="cpu" or not bool(torch.isfinite(x).all()):raise ValueError("invalid native input")
        self.memory.step(torch.tanh(self.projection@x))

class SlowDriveModel:
    """Bounded current from a trained conductance predictor (not equal physical units)."""
    def __init__(self,x,y,ridge=.1):
        if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or x.dtype!=torch.float32 or y.dtype!=torch.float32 or not bool(torch.isfinite(x).all() and torch.isfinite(y).all()) or not math.isfinite(ridge) or ridge<=0:
            raise ValueError("invalid observed training rows")
        self.mean=y.mean(0);self.scale=y.std(0,unbiased=False).clamp(min=1e-3)
        a=torch.cat((x,torch.ones(len(x),1)),1).double()
        self.w=torch.linalg.solve(a.T@a+ridge*torch.eye(a.shape[1],dtype=torch.float64),a.T@y.double()).float()
    def predict(self,z):
        if z.shape[-1]+1!=len(self.w) or z.dtype!=torch.float32 or not bool(torch.isfinite(z).all()):raise ValueError("invalid pre-observation slow state")
        return torch.cat((z,torch.ones((*z.shape[:-1],1))),-1)@self.w
    def current(self,z,gain):
        if not math.isfinite(gain) or not 0<=gain<=8:raise ValueError("invalid gain")
        return gain*torch.tanh((self.predict(z)-self.mean)/self.scale)
    def report(self):
        return dict(decoder_bytes=sum(z.numel()*z.element_size() for z in (self.mean,self.scale,self.w)))
