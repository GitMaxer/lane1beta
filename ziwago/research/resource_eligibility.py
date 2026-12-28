"""Research-only local sensitivity of Lane's external-clocked synaptic resource.

Tracks derivative of resource wrt presynaptic pulse gain, not derivative of
resource wrt fixed feedforward slow weight (which is zero under fixed inputs).
"""
from __future__ import annotations
import math
import torch

class ResourceEligibility:
    def __init__(self,mask):
        if mask.ndim!=2 or mask.dtype!=torch.bool:raise ValueError("invalid native mask")
        self.mask=mask.clone();self.e=torch.zeros(mask.shape,dtype=torch.float64)
    def step(self,before,after,pre,dpre,dt,gln):
        if before.shape!=self.mask.shape or after.shape!=self.mask.shape or pre.shape!=self.mask.shape[1:] or dpre.shape!=pre.shape or not math.isfinite(dt) or dt<=0 or not math.isfinite(gln) or any(not torch.isfinite(v).all() for v in (before,after,pre,dpre)):raise ValueError("invalid resource receipt")
        rho=math.exp(-dt*max(0.,gln)/500.)
        rec=before.double()*rho+(1-rho);r=rec.clamp(.05,1.)
        e=self.e*rho*((rec>.05)&(rec<1.))
        x=pre.double()[None,:]*self.mask;sp=x.clamp(0,1)
        dp=dpre.double()[None,:]*self.mask*((x>0)&(x<1))
        proposal=r-.15*sp;self.e=(e-.15*dp)*(proposal>.05)
        if float((proposal.clamp_min(.05)-after.double()).abs().max())>2e-6:raise RuntimeError("native resource clock mismatch")
        return self.e
    def drive_jacobian(self,w,probe,gain=1.):
        if w.shape!=self.mask.shape or probe.shape!=self.mask.shape[1:] or not torch.isfinite(w).all() or not torch.isfinite(probe).all():raise ValueError("invalid native drive receipt")
        return w.double()*self.mask*self.e*probe.double()[None,:]*float(gain)
