"""Research-only directional margin guard on actual old teacher traces.

For a proposed single-column rank-one write w_c += t u, each old teacher
pair has slope +/- x_i·u. If the updated column is its target, compare to
the strongest other column; otherwise compare the target to this column.
Bound t analytically so the old pair's margin cannot cross
min(current_margin, protected_margin). Cap the step along the same direction
rather than clipping the whole column. This is a finite training-trace
constraint, not held-out retention or an output policy.
"""
from __future__ import annotations
import math
import torch

class TraceGuard:
    @torch.no_grad()
    def __init__(self,weights,features,targets,*,margin=.1):
        if (features.ndim!=2 or len(features)==0 or len(features)>256 or features.shape[1]!=weights.shape[0]
             or targets.shape!=(len(features),) or targets.dtype!=torch.long or not 0<=margin<=1
             or bool(((targets<0)|(targets>=weights.shape[1])).any()) or not bool(torch.isfinite(features).all())):
            raise ValueError("invalid bounded real teacher trace geometry")
        self.x=features.to(weights).double().clone();self.targets=targets.to(weights.device).clone();self.margin=float(margin)
        # One full observed score table, then local changed-column repair.
        self.s=self.x@weights.double()
        self.rows=torch.arange(len(self.x),device=weights.device)
    @torch.no_grad()
    def pair_margin(self,col):
        y=self.s[self.rows,self.targets]
        other=self.s[:,col].clone()
        own=self.targets==col
        if bool(own.any()):
            z=self.s[own].clone();z[:,col]=-torch.inf
            other[own]=z.max(1).values
        return y-other
    @torch.no_grad()
    def bound(self,col,direction,proposed_step):
        margin=self.pair_margin(col)
        slope=(self.x@direction.double())*torch.where(self.targets==col,1.,-1.)
        floor=torch.minimum(margin,torch.full_like(margin,self.margin))
        negative=slope<0
        limit=float(((margin[negative]-floor[negative])/(-slope[negative])).min()) if bool(negative.any()) else math.inf
        return max(0.,min(float(proposed_step),limit)),floor
    @torch.no_grad()
    def repair_and_verify(self,col,weights,floor):
        self.s[:,col]=self.x@weights[:,col].double()
        if bool((self.pair_margin(col)<floor-5e-6).any()):raise RuntimeError("actual rounded local write violates old training margin")
    @torch.no_grad()
    def check(self,weights):
        actual=self.x@weights.double()
        err=float((actual-self.s).abs().max())
        if err>2e-6:raise RuntimeError("old trace score cache drift")
        return err

def norm_step_bound(old,direction,radius):
    # ||old + t direction||^2 <= radius^2, t>=0
    a=float(direction.double().square().sum());b=float((old.double()*direction.double()).sum())
    gap=radius*radius-float(old.double().square().sum())
    if a<=1e-12 or not math.isfinite(a+b+gap) or gap<-2e-6:
        raise ValueError("directional norm cap source outside bound")
    disc=b*b+a*max(0.,gap)
    return max(0.,(-b+math.sqrt(max(0.,disc)))/a)

@torch.no_grad()
def guarded_column_write(weights,read,col,signed_step,anchor_norms,cap,guard):
    old=weights[:,col].clone();dir=read.to(weights)*(1. if signed_step>=0 else -1.)
    norm_limit=norm_step_bound(old,dir,float(anchor_norms[col])*cap)
    requested=min(abs(float(signed_step)),norm_limit)
    step,floor=guard.bound(col,dir,requested)
    updated=old+step*dir
    if not bool(torch.isfinite(updated).all()):raise RuntimeError("local proposal nonfinite")
    weights[:,col].copy_(updated)
    try:guard.repair_and_verify(col,weights,floor)
    except Exception:
        weights[:,col].copy_(old);guard.s[:,col]=guard.x@old.double();raise
    return dict(column=col,requested_step=abs(float(signed_step)),norm_bounded_step=requested,
                applied_step=step,guard_limited=step+1e-10<requested,
                delta_norm=float((weights[:,col]-old).double().norm()))
