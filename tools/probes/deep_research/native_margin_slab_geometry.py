"""Research candidate: exact per-source-row feasible interval for a shared direction.

When proposal column coefficients are fixed, old score margin slopes factor
into (coeff[target]-coeff[rival]) * (source_row @ direction). The interval
is a sufficient and necessary condition for those linear scores before
rounding, with all untouched competitors reduced by their true maximum.
No learning, labels beyond physical source rows, or default code changes.
"""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def direction_intervals(scores, targets, eos, content_floor, role_floor, coefficients, *, tolerance=2e-6):
    if (scores.ndim!=2 or len(scores)<1 or scores.shape[1]<3
            or targets.shape!=(len(scores),) or targets.dtype!=torch.long
            or content_floor.shape!=targets.shape or role_floor.shape!=targets.shape
            or type(eos) is not int or not 0<=eos<scores.shape[1]
            or not isinstance(coefficients,dict) or not coefficients
            or any(type(c) is not int or not 0<=c<scores.shape[1] or not math.isfinite(float(v)) for c,v in coefficients.items())
            or not 0<tolerance<=2e-6 or bool(((targets<0)|(targets>=scores.shape[1])).any())
            or not all(bool(torch.isfinite(v).all()) for v in (scores,content_floor,role_floor))):
        raise ValueError("invalid bounded shared-direction constraints")
    s=scores.double(); y=targets.to(s.device); cf=content_floor.to(s); rf=role_floor.to(s)
    cont=y!=eos; row=torch.arange(len(s),device=s.device)
    target=s[row,y]; coeff_target=torch.zeros_like(target)
    for c,v in coefficients.items():coeff_target[y==c]=float(v)
    lower=torch.full_like(target,-torch.inf);upper=torch.full_like(target,torch.inf)
    def constrain(slack,coeff,mask):
        nonlocal lower,upper
        if bool((slack[mask]<-tolerance).any()):
            raise RuntimeError("source row already violates original floor")
        # A tiny negative residual within numerical certificate tolerance is
        # treated as binding rather than granting an additional slack budget.
        slack=slack.clamp_min(0.)
        pos=mask&(coeff>0.);neg=mask&(coeff<0.)
        lower[pos]=torch.maximum(lower[pos],-slack[pos]/coeff[pos])
        upper[neg]=torch.minimum(upper[neg],slack[neg]/(-coeff[neg]))
    for c,v in coefficients.items():
        relevant=y!=c
        floor=torch.where(cont & (c!=eos),cf,rf)
        constrain(target-s[:,c]-floor,coeff_target-float(v),relevant)
    # Exact maximum unchanged content rival; same coefficient 0 for each.
    unchanged=s.clone()
    unchanged[:,sorted(coefficients)]=-torch.inf
    unchanged[row,y]=-torch.inf
    unchanged[:,eos]=-torch.inf
    competitor=unchanged.max(dim=1).values
    constrain(target-competitor-torch.where(cont,cf,rf),coeff_target,torch.isfinite(competitor))
    if eos not in coefficients:
        constrain(target-s[:,eos]-rf,coeff_target,cont)
    if bool((lower>upper).any() or (lower>0).any() or (upper<0).any()):
        raise RuntimeError("invalid feasible interval")
    return lower,upper

@torch.no_grad()
def project_binding_conflicts(features, read, lower, upper, reference, *, active_tolerance=1e-10, budget_sq=None):
    """Conservative direction search: only conflicting zero-slack row equalities.

    Not an optimal slab solver. Preserve the reference direction's L2 norm,
    iteratively add rows that would violate a binding sign, and perform exact
    interval validation for the returned common direction. If remaining
    finite-slack constraints fail, backtrack along the segment from a known
    feasible reference (the ball is convex). A fail-closed caller must still
    validate full rounded writes and source-column spheres.
    """
    X=features.double();x=read.to(X);r=reference.to(X)
    lo=lower.to(X);hi=upper.to(X)
    if (X.ndim!=2 or x.shape!=(X.shape[1],) or r.shape!=x.shape or lo.shape!=(len(X),) or hi.shape!=lo.shape
            or not all(bool(torch.isfinite(z).all()) for z in (X,x,r)) or bool(torch.isnan(lo).any()|torch.isnan(hi).any())
            or bool((lo>hi).any()) or not 0<active_tolerance<=1e-8):
        raise ValueError("invalid projection geometry")
    ref_sq=float(r.square().sum())
    rr=ref_sq if budget_sq is None else float(budget_sq)
    if not math.isfinite(rr) or rr<0. or ref_sq>rr+1e-9*max(1.,rr):
        raise ValueError("reference exceeds direction budget")
    base=X@r
    if bool(((base<lo-active_tolerance)|(base>hi+active_tolerance)).any()):
        raise ValueError("reference not certified feasible")
    if rr<=1e-24:
        return r.clone(),dict(binding_rows=0,rank=0,scale=0.,gain=float(x@r),fallback=True)
    desired=x*(math.sqrt(rr)/float(x.norm())) if float(x.norm())>0 else r
    active=torch.zeros(len(X),dtype=torch.bool,device=X.device)
    d=desired;rank=0
    for _ in range(len(X)+1):
        a=X@d
        add=((a<lo-active_tolerance)&(lo>=-active_tolerance))|((a>hi+active_tolerance)&(hi<=active_tolerance))
        add&=~active
        if not bool(add.any()):break
        active|=add
        mat=X[active];_,s,vh=torch.linalg.svd(mat,full_matrices=False)
        if not len(s) or float(s[0])<=0:break
        rank=int((s>max(mat.shape)*torch.finfo(mat.dtype).eps*float(s[0])).sum())
        Q=vh[:rank].T
        p=x-Q@(Q.T@x)
        d=p*(math.sqrt(rr)/float(p.norm())) if float(p.norm())>1e-12 else r
    # Finite slack constraints: exact largest common interpolation from
    # feasible reference. No per-row loosening; numerical tolerance later
    # checked by original full-vocabulary rounded guard.
    slopes=X@(d-r);scale=1.
    up=(slopes>0.)&torch.isfinite(hi)
    dn=(slopes<0.)&torch.isfinite(lo)
    if bool(up.any()):scale=min(scale,float(((hi[up]-base[up]).clamp_min(0.)/slopes[up]).min()))
    if bool(dn.any()):scale=min(scale,float(((base[dn]-lo[dn]).clamp_min(0.)/(-slopes[dn])).min()))
    d=r+scale*(d-r)
    vals=X@d
    invalid=bool(((vals<lo-active_tolerance)|(vals>hi+active_tolerance)).any()) or float(d.square().sum())>rr+1e-9*max(1.,rr)
    fallback=invalid or float(x@d)<float(x@r)-1e-10
    if fallback:d=r.clone();scale=0.
    return d,dict(binding_rows=int(active.sum()),rank=rank,scale=scale,gain=float(x@d),fallback=fallback)
