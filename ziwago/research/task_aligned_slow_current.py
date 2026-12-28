"""Research-only source-supervised compact memory feedback into native cells.

Fit latent class directions and existing native class mean population traces
on labelled training recordings. At inference only prior causal memory is
used. No label, target token, or future input injected.
"""
from __future__ import annotations
import math
import torch

class TaskAlignedSlowCurrent:
    def __init__(self,memory,rate,labels,classes,ridge=.1):
        if (memory.ndim!=2 or rate.ndim!=2 or len(memory)!=len(rate) or labels.shape!=(len(memory),)
            or memory.dtype!=torch.float32 or rate.dtype!=torch.float32 or labels.dtype!=torch.int64
            or type(classes) is not int or classes<2 or not bool(torch.isfinite(memory).all() and torch.isfinite(rate).all())
            or not math.isfinite(ridge) or ridge<=0 or bool(((labels<0)|(labels>=classes)).any())):raise ValueError("invalid labelled source observations")
        y=torch.nn.functional.one_hot(labels,classes).double()
        counts=y.sum(0)
        if bool((counts==0).any()):raise ValueError("missing source class")
        a=torch.cat((memory,torch.ones(len(memory),1)),1).double()
        latent=torch.linalg.solve(a.T@a+ridge*torch.eye(a.shape[1],dtype=torch.float64),a.T@y)
        means=(y.T@rate.double())/counts[:,None];means-=means.mean(0)
        self.w=(latent@means).float()
        pred=a.float()@self.w
        self.mean=pred.mean(0);self.scale=pred.std(0,unbiased=False).clamp(min=1e-3)
    def predict(self,z):
        if z.shape[-1]+1!=len(self.w) or z.dtype!=torch.float32 or not bool(torch.isfinite(z).all()):raise ValueError("invalid causal latent state")
        return torch.cat((z,torch.ones((*z.shape[:-1],1))),-1)@self.w
    def current(self,z,gain):
        if not math.isfinite(gain) or not 0<=gain<=8:raise ValueError("invalid gain")
        return gain*torch.tanh((self.predict(z)-self.mean)/self.scale)
    def report(self):
        return dict(decoder_bytes=sum(z.numel()*z.element_size() for z in (self.mean,self.scale,self.w)))
