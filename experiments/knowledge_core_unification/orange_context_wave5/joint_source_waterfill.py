"""Full-vocabulary target margin across teacher and current same-source onset.

Research-only coefficient oracle. Fixed direction with positive support for
both actual rows. Target token supplied by the actual native teacher event;
no output rule, new labels, held-out rows, or source authority is inferred.
"""
from __future__ import annotations
import math
import torch

def _coefficients(bounds):
    """Minimum squared coefficient norm for h_target - h_rival >= bounds."""
    positive=bounds[bounds>0]
    h=torch.zeros_like(bounds)
    if not len(positive):return h,0.
    u=positive.sort(descending=True).values
    z=u.cumsum(0)/torch.arange(2,2+len(u),dtype=u.dtype,device=u.device)
    active=int((u>z).sum())
    if not active:raise ArithmeticError('positive bounds without active rival')
    top=float(z[active-1])
    return -torch.clamp(bounds-top,min=0),top

@torch.no_grad()
def joint_source_waterfill(scores,target,support,budget,cap=.10,*,iterations=32,sparse=True):
    """Maximize worst full-vocabulary target margin to fixed cap and norm.

    The exact active rival union at cap bounds every lower feasible margin.
    Feasibility at any margin is a single min-norm star of linear constraints.
    Bisection retains a feasible lower endpoint; it never amplifies the budget.
    """
    if (not isinstance(scores,torch.Tensor) or scores.ndim!=2 or len(scores)!=2
        or scores.shape[1]<2 or type(target) is not int or not 0<=target<scores.shape[1]
        or not bool(torch.isfinite(scores).all()) or not math.isfinite(budget) or budget<0
        or not math.isfinite(cap) or not 0<cap<=1 or not 1<=iterations<=64):
        raise ValueError('invalid joint-source competition')
    s=scores.double();p=torch.as_tensor(support,dtype=torch.float64,device=s.device)
    if p.shape!=(2,) or not bool(torch.isfinite(p).all()) or bool((p<=1e-10).any()):
        raise ValueError('nonpositive teacher/live direction support')
    gap=s[:,target,None]-s
    gap[:,target]=torch.inf
    old=gap.min(dim=1).values
    base=float(old.min())
    max_bounds=((cap-gap)/p[:,None]).clamp(min=0).max(dim=0).values
    max_bounds[target]=0.
    if sparse:
        cols=torch.where(max_bounds>0)[0]
    else:
        cols=torch.arange(s.shape[1],device=s.device);cols=cols[cols!=target]
    g=gap[:,cols]
    def solve(m):
        b=((m-g)/p[:,None]).clamp(min=0).max(dim=0).values if len(cols) else s.new_empty((0,))
        h,z=_coefficients(b)
        required=math.sqrt(float(h.square().sum())+z*z)
        return h,z,required
    cap_h,cap_z,cap_norm=solve(cap)
    lo=min(cap,base);hi=cap
    best=(torch.zeros_like(cols,dtype=torch.float64),0.,0.)
    if cap_norm<=budget:
        lo=cap;best=(cap_h,cap_z,cap_norm)
    elif budget>0:
        for _ in range(iterations):
            mid=(lo+hi)*.5
            v=solve(mid)
            if v[2]<=budget:lo=mid;best=v
            else:hi=mid
    h=s.new_zeros(s.shape[1]);h[cols]=best[0];h[target]=best[1]
    measured=float(h.norm())
    # Account for the exact assembled-vector reduction; tiny final roundoff
    # must not produce an over-budget coefficient vector.
    if measured>budget and measured>0:
        h*=budget/measured
    new=s+p[:,None]*h[None,:]
    margins=new[:,target,None]-new;margins[:,target]=torch.inf
    attained=margins.min(dim=1).values
    if bool((attained<old-2e-12).any()) or float(h.norm())>budget+1e-12:
        raise ArithmeticError('invalid joint-source certificate')
    if float(attained.min())<lo-2e-10:
        raise ArithmeticError('assembled full-vocab margin below feasible bound')
    return h,dict(pre_margins=old.tolist(),predicted_margins=attained.tolist(),
                  requested_unbounded_norm=cap_norm,stock_budget=budget,
                  target_coeff=float(h[target]),active_rivals=int((h<0).sum()),
                  active_cap_rivals=int((max_bounds>0).sum()),margin_lower=lo,
                  margin_upper=hi,bisection_gap=hi-lo,iterations=iterations,
                  joint_support=p.tolist(),requested_norm=float(h.norm()))
