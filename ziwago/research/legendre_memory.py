"""Research-only fixed Legendre delay memory, exact ZOH discretization."""
from __future__ import annotations
import math
import torch

class LegendreMemory:
    def __init__(self,width,window,order=8):
        if type(width) is not int or width<1 or type(order) is not int or not 1<=order<=32 or not math.isfinite(window) or window<=0:
            raise ValueError("invalid bounded delay-memory geometry")
        self.width=width;self.order=order;self.window=float(window)
        a=torch.tensor([[(2*i+1)*(-1 if i<j else (-1)**(i-j+1)) for j in range(order)] for i in range(order)],dtype=torch.float64)/window
        b=torch.tensor([(2*i+1)*(-1)**i for i in range(order)],dtype=torch.float64)/window
        block=torch.zeros(order+1,order+1,dtype=torch.float64);block[:order,:order]=a;block[:order,-1]=b
        disc=torch.matrix_exp(block)
        self.a=disc[:order,:order].float();self.b=disc[:order,-1:].float()
        self.state=torch.zeros(order,width,dtype=torch.float32)
        if float(torch.linalg.eigvals(self.a.double()).abs().max())>=1:raise ValueError("discrete delay recurrence not stable")
    @torch.no_grad()
    def step(self,x):
        if x.shape!=(self.width,) or x.dtype!=torch.float32 or x.device.type!="cpu" or not bool(torch.isfinite(x).all()):raise ValueError("invalid actual event input")
        v=self.a@self.state+self.b*x[None,:]
        if not bool(torch.isfinite(v).all()):raise ValueError("nonfinite delay memory")
        self.state=v
        return v
    def report(self):
        return dict(state_bytes=self.state.numel()*4,parameter_bytes=(self.a.numel()+self.b.numel())*4,spectral_radius=float(torch.linalg.eigvals(self.a.double()).abs().max()))
