"""Research-only associative local resource sensitivity receipts."""
from __future__ import annotations
import math
import torch

def coefficients(before,after,pre,dpre,dt,gln,mask):
    if mask.ndim!=2 or mask.dtype!=torch.bool or before.shape!=mask.shape or after.shape!=mask.shape or pre.shape!=mask.shape[1:] or dpre.shape!=pre.shape or not math.isfinite(dt) or dt<=0 or not math.isfinite(gln) or any(not torch.isfinite(v).all() for v in (before,after,pre,dpre)):raise ValueError("invalid native resource observations")
    active=mask.any(0);ix=mask.to(torch.int64).argmax(0);cols=torch.arange(len(ix));b=before[ix,cols];a=after[ix,cols]
    if bool(((before!=b[None,:])&mask).any() or ((after!=a[None,:])&mask).any()):raise ValueError("nonfactorable resource")
    rho=math.exp(-dt*max(0.,gln)/500.);rec=b.double()*rho+(1-rho);u=rec.clamp(.05,1.)
    p=pre.double();dp=dpre.double()*((p>0)&(p<1));proposal=u-.15*p.clamp(0,1);live=(proposal>.05)&active
    if bool(active.any()) and float((proposal.clamp_min(.05)[active]-a.double()[active]).abs().max())>2e-6:raise RuntimeError("native resource clock mismatch")
    return rho*((rec>.05)&(rec<1.)&live).double(),-.15*dp*live
class AffineEligibilityWindow:
    def __init__(self,width):
        if type(width) is not int or width<1:raise ValueError("invalid trace width")
        self.a=torch.ones(width,dtype=torch.float64);self.b=torch.zeros_like(self.a);self.ticks=0
    def add(self,a,b):
        if a.shape!=self.a.shape or b.shape!=self.b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError("invalid local affine receipt")
        self.b=a*self.b+b;self.a=a*self.a;self.ticks+=1
    def apply(self,e):
        if e.shape!=self.a.shape or not torch.isfinite(e).all():raise ValueError("invalid prior trace")
        return self.a*e+self.b
    def reset(self):
        self.a.fill_(1.);self.b.zero_();self.ticks=0
