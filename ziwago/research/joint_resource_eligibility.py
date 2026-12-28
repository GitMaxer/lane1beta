"""Research-only joint native STP input-gain and recovery-rate sensitivity."""
from __future__ import annotations
import torch
from .resource_eligibility import ResourceEligibility
from .resource_rate_eligibility import ResourceRateEligibility

class JointResourceEligibility:
    def __init__(self,mask,channels):
        if not channels or len(set(channels))!=len(channels) or min(channels)<0 or max(channels)>=mask.shape[1]:raise ValueError("invalid active gain channels")
        self.channels=tuple(channels);self.gain=ResourceEligibility(mask);self.rate=ResourceRateEligibility(mask)
    def step(self,before,after,pre,dpre,dt,gln,drate):
        self.gain.step(before,after,pre,dpre,dt,gln)
        self.rate.step(before,after,pre,dt,gln,drate)
    def jacobian(self,w,probe,gain=1.):
        g=self.gain.drive_jacobian(w,probe,gain)[:,list(self.channels)]
        r=self.rate.drive_jacobian(w,probe,gain)
        return torch.cat((g,r[:,None]),dim=1)

def damped_update(theta,J,residual,damping=1e-7,step=.8):
    if J.ndim!=2 or len(J)!=len(residual) or J.shape[1]!=len(theta) or not torch.isfinite(J).all() or not torch.isfinite(residual).all() or not 0<damping or not 0<step<=1:raise ValueError("invalid joint resource observations")
    a=J.double();r=residual.double();G=a.T@a/len(a);gradient=a.T@r/len(a)
    delta=torch.linalg.solve(G+damping*torch.eye(len(theta),dtype=torch.float64),gradient)
    out=theta.double()-step*delta
    out[:-1]=out[:-1].clamp(.5,1.5);out[-1]=out[-1].clamp(.1,6.)
    sv=torch.linalg.svdvals(a);return out.float(),dict(rank=int((sv>max(float(sv[0])*1e-6,1e-12)).sum()),singular_values=sv.tolist(),gradient_norm=float(gradient.norm()))
