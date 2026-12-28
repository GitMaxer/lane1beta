"""Research-only native recovery-rate sensitivity over physical resource ticks."""
from __future__ import annotations
import math
import torch

class ResourceRateEligibility:
    def __init__(self,mask):
        if mask.ndim!=2 or mask.dtype!=torch.bool:raise ValueError("invalid native mask")
        self.mask=mask.clone();self.e=torch.zeros(mask.shape,dtype=torch.float64)
    def step(self,before,after,pre,dt,gln,drate):
        if before.shape!=self.mask.shape or after.shape!=self.mask.shape or pre.shape!=self.mask.shape[1:] or not all(math.isfinite(v) for v in (dt,gln,drate)) or dt<=0 or gln<0 or any(not torch.isfinite(v).all() for v in (before,after,pre)):raise ValueError("invalid resource receipt")
        rho=math.exp(-dt*gln/500.);b=before.double();rec=b*rho+(1-rho);u=rec.clamp(.05,1.)
        e=(self.e*rho+(dt/500.)*rho*(1-b)*drate)*((rec>.05)&(rec<1.))
        proposal=u-.15*(pre.double()[None,:]*self.mask).clamp(0,1);self.e=e*(proposal>.05)
        if float((proposal.clamp_min(.05)-after.double()).abs().max())>2e-6:raise RuntimeError("native resource clock mismatch")
        return self.e
    def drive_jacobian(self,w,probe,gain=1.):
        if w.shape!=self.mask.shape or probe.shape!=self.mask.shape[1:] or not torch.isfinite(w).all() or not torch.isfinite(probe).all():raise ValueError("invalid native drive receipt")
        return (w.double()*self.mask*self.e*probe.double()[None,:]*float(gain)).sum(1)
