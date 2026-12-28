"""Detached four-role LIF local memory circuit candidate.

Inspired by LRMM (ICML 2026), not a reproduction of trained paper model.
Fixed scalar input modulation and synapses; no learned feedback matrices,
native clock changes, weight writes or altered hippocampus. Per coordinate
four membrane and four spike values equal eight native FP32 trace slots.
"""
from __future__ import annotations
import math
import torch


class FourLIFMemoryShadow:
    def __init__(self,width,*,feedback=0.,threshold=.25,input_gated=False):
        if (type(width) is not int or not 1<=width<=4096 or type(feedback) not in (int,float)
                or not math.isfinite(feedback) or not 0<=feedback<=.5 or type(threshold) not in (int,float)
                or not math.isfinite(threshold) or not 0<threshold<=1 or type(input_gated) is not bool):
            raise ValueError("invalid bounded shadow")
        self.width=width;self.feedback=float(feedback);self.threshold=float(threshold);self.input_gated=input_gated
        self.alpha=torch.tensor([.78,.995,.98,.90],dtype=torch.float32)
        self.u=torch.zeros(4,width,dtype=torch.float32)
        self.s=torch.zeros_like(self.u)

    @torch.no_grad()
    def step(self,ec):
        if (not isinstance(ec,torch.Tensor) or ec.shape!=(self.width,) or ec.dtype!=torch.float32
                or ec.device.type!="cpu" or not torch.isfinite(ec).all()):
            raise ValueError("finite native EC vector required")
        # Paper-style causal I -> M -> C -> O schedule; M reads previous C,
        # C reads fresh I,M. Fixed signed, zero-centered clipping is a new
        # comparator, not the paper's learned global modulation.
        x=ec;old_s=self.s;new_u=torch.empty_like(self.u);new_s=torch.empty_like(self.s)
        # Gated variant receives only a measured, local current-event
        # condition. It does not know delay, labels, or future input.
        gate=(x!=0).float() if self.input_gated else 1.
        prev_out=old_s[3]*gate
        currents=(torch.clamp(1.5*x+.1*prev_out,-.5,.5),
                  torch.clamp(.5*x+.1*prev_out,-.5,.5)+self.feedback*old_s[2]*gate)
        for k in (0,1,2,3):
            if k<2:current=currents[k]
            elif k==2:current=.28*new_s[0]+.28*new_s[1]
            else:current=.22*new_s[2]+torch.clamp(.25*x-.1*prev_out,-.5,.5)
            new_u[k]=self.alpha[k]*(self.u[k]-self.threshold*old_s[k])+current
            new_s[k]=(new_u[k]>=self.threshold).float()
        if not torch.isfinite(new_u).all():raise ValueError("shadow membrane overflow")
        self.u=new_u;self.s=new_s
        return torch.cat((self.u,self.s),dim=0)

    def state_bytes(self):
        # Fixed Python scalar parameters are separate; report tensor
        # dynamic bytes and alpha tensor bytes explicitly.
        return (self.u.numel()+self.s.numel())*4
