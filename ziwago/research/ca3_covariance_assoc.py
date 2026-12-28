"""Research-only shared key covariance residual CA3 write.

Not a full row-specific Kalman posterior: one shared covariance
for leave-own-coordinate gains, native zero diagonal and box.
"""
from __future__ import annotations
import torch

class CovarianceAssoc:
    def __init__(self,width,mode="full"):
        if type(width) is not int or width<2 or mode not in ("diag","full","surprise"):raise ValueError("invalid bounded covariance geometry")
        self.width=width;self.mode=mode
        self.p=torch.ones(width,dtype=torch.float64) if mode=="diag" else torch.eye(width,dtype=torch.float64)
    def state_bytes(self):return self.p.numel()*self.p.element_size()
    @torch.no_grad()
    def step(self,w,key,value):
        n=self.width
        if (w.shape!=(n,n) or key.shape!=(n,) or value.shape!=(n,)
            or any(t.dtype!=torch.float32 or t.device.type!="cpu" or not bool(torch.isfinite(t).all()) for t in (w,key,value))
            or bool(w.diag().count_nonzero()) or not bool((w.abs()<=1).all())
            or not bool(((key==1)|(key==-1)).all()) or not bool(((value==1)|(value==-1)).all())):raise ValueError("invalid native association inputs")
        k=key.double();v=value.double();base=w.double()
        residual=v-base@k;z=k/n**.5
        masked=k.repeat(n,1);masked.fill_diagonal_(0.)
        noise=.1
        if self.mode=="diag":
            p=self.p+.01;gain=masked*p
            pz=p*z
            posterior=p-pz.square()/(noise+z@pz)
            if not bool((posterior>0).all()):raise ValueError("nonpositive diagonal uncertainty")
        else:
            p=self.p+.01*torch.eye(n,dtype=torch.float64)
            if self.mode=="surprise":p+=.5*residual.square().mean().clamp(max=4.)*torch.outer(z,z)
            gain=masked@p.T;gain.fill_diagonal_(0.)
            pz=p@z
            posterior=p-torch.outer(pz,pz)/(noise+z@pz)
            posterior=(posterior+posterior.T)*.5
            if float(torch.linalg.eigvalsh(posterior).min())<=0:raise ValueError("nonpositive full uncertainty")
        den=noise*n+(gain*masked).sum(1)
        if not bool((den>0).all()):raise ValueError("invalid masked gain denominator")
        out=(base+residual[:,None]*gain/den[:,None]).clamp(-1.,1.).float();out.fill_diagonal_(0.)
        if not bool(torch.isfinite(out).all()):raise ValueError("nonfinite association candidate")
        self.p=posterior
        return out
