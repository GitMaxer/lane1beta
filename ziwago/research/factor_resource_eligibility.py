"""Lossless presynaptic-factor trace when native resource equality permits it."""
from __future__ import annotations
import math
import torch

class FactorResourceEligibility:
    def __init__(self,mask):
        if mask.ndim!=2 or mask.dtype!=torch.bool:raise ValueError("invalid native mask")
        self.mask=mask.clone();self.e=torch.zeros(mask.shape[1],dtype=torch.float64)
    def step(self,before,after,pre,dpre,dt,gln):
        if before.shape!=self.mask.shape or after.shape!=self.mask.shape or pre.shape!=self.mask.shape[1:] or dpre.shape!=pre.shape or not math.isfinite(dt) or dt<=0 or not math.isfinite(gln) or any(not torch.isfinite(v).all() for v in (before,after,pre,dpre)):raise ValueError("invalid resource receipt")
        active=self.mask.any(0);ix=self.mask.to(torch.int64).argmax(0);cols=torch.arange(len(ix))
        b=before[ix,cols];a=after[ix,cols]
        if bool(((before!=b[None,:])&self.mask).any() or ((after!=a[None,:])&self.mask).any()):raise ValueError("nonfactorable native resource")
        rho=math.exp(-dt*max(0.,gln)/500.);rec=b.double()*rho+(1-rho);u=rec.clamp(.05,1.)
        e=self.e*rho*((rec>.05)&(rec<1.));x=pre.double();dp=dpre.double()*((x>0)&(x<1))
        proposal=u-.15*x.clamp(0,1);self.e=(e-.15*dp)*(proposal>.05)*active
        if bool(active.any()) and float((proposal.clamp_min(.05)[active]-a.double()[active]).abs().max())>2e-6:raise RuntimeError("native resource clock mismatch")
        return self.e
    def drive_jacobian(self,w,probe,gain=1.):
        if w.shape!=self.mask.shape or probe.shape!=self.mask.shape[1:] or not torch.isfinite(w).all() or not torch.isfinite(probe).all():raise ValueError("invalid native drive receipt")
        return w.double()*self.mask*self.e[None,:]*probe.double()[None,:]*float(gain)
