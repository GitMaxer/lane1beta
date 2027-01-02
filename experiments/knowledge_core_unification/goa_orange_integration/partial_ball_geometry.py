"""Conservative joint ball geometry on incomplete product-simplex coordinates.

All centers are fully observed simplex weights; unknown candidate facets
remain free. A convex combination of squared-distance violations has an
independent minimum at the center barycenter on every missing exact simplex. Under the
accepted numerical simplex tolerance the ambient minimum is still a
conservative lower bound even if the barycenter is slightly off-simplex.
Positive lower certificate excludes every completion. The pair-distance
variance form avoids subtractive cancellation; no completed point returned.
"""
from dataclasses import dataclass,field
import numpy as np
from .prepared_facet_metric import _validate

@dataclass(frozen=True)
class BallDecision:
    state:int
    method:str
    certificate_weights:tuple=()
    certified_lower:float|None=None
    pair_checks:int=0
    dual_calls:int=0
    execution_permitted:bool=field(default=False,init=False)

def _problem(centers,radii,point,weights,tolerance):
    c=np.asarray(centers,dtype=np.float64);r=np.asarray(radii,dtype=np.float64);p=np.asarray(point,dtype=np.float64)
    if c.ndim!=3 or c.shape[2]!=3 or not 1<=len(c)<=16 or not 1<=c.shape[1]<=64 or p.shape!=c.shape[1:]or r.shape!=(len(c),):raise ValueError('bounded full-center simplex ball inventory')
    ck,c=_validate(c)
    if not ck.all():raise ValueError('prototype centers must be fully observed')
    pk,p=_validate(p)
    w=np.ones(c.shape[1])if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(c.shape[1],)or not np.isfinite(w).all()or(w<=0).any()or(w>1e6).any()or not np.isfinite(r).all()or(r<0).any()or(r>1e9).any():raise ValueError('bounded positive metric and squared radii')
    if not np.isfinite(tolerance)or not 0<=tolerance<=1e-4:raise ValueError('bounded ball tolerance')
    # Known observations only; no imputation of p in missing facets.
    known=np.sum(np.sum((c[:,pk]-p[None,pk])**2,axis=-1)*w[pk],axis=-1)
    missing=c[:,~pk];mw=w[~pk]
    vertex=1+np.sum(missing*missing,axis=-1)-2*missing.min(axis=-1)
    max_extra=np.sum(vertex*mw,axis=-1)
    # Weighted variance equals half of pairwise squared center distance.
    # This nonnegative form avoids cancellation of E||c||²-||mean||².
    D=np.sum(np.sum((missing[:,None]-missing[None,:])**2,axis=-1)*mw,axis=-1)
    L=known-r;U=known+max_extra-r
    scale=np.maximum(1.,np.abs(r)+2.*np.sum(w))
    pad=(tolerance+1024*np.finfo(np.float64).eps)*scale
    return L,U,D,pad,pk

def _verify(L,D,pad,lam):
    a=np.asarray(lam,dtype=np.float64)
    if a.shape!=L.shape or not np.isfinite(a).all()or(a<0).any():return None
    with np.errstate(over='ignore',invalid='ignore'):total=float(a.sum())
    if not np.isfinite(total)or total<=0:return None
    a=a/total
    lower=float(np.sum(a*L)+.5*np.sum((a[:,None]*a[None,:])*D))-float(np.max(pad))
    return (tuple(map(float,a)),lower)if lower>0. else None

def partial_ball_membership(centers,radii,point,*,weights=None,mode='independent',max_pairs=64,tolerance=1e-10):
    if mode not in ('independent','pair','dual')or type(max_pairs)is not int or not 0<=max_pairs<=120:raise ValueError('bounded ball proposal policy')
    L,U,D,pad,pk=_problem(centers,radii,point,weights,tolerance)
    i=int(np.argmax(L-pad))
    if L[i]>pad[i]:
        w=np.zeros(len(L));w[i]=1.
        return BallDecision(-1,'independent_outside',tuple(w.tolist()),float(L[i]-pad[i]))
    if np.all(U < -pad):return BallDecision(1,'all_completions_inside')
    if mode=='independent'or pk.all():return BallDecision(0,'unresolved')
    if mode=='pair':
        order=np.argsort(-(L-pad),kind='stable');checks=0
        for a,i in enumerate(order):
            for j in order[a+1:]:
                if checks>=max_pairs:return BallDecision(0,'pair_budget_unresolved',pair_checks=checks)
                checks+=1;s=float(D[i,j]);t=float(np.clip((L[i]-L[j]+s)/(2*s),0.,1.))if s>0. else float(L[i]>=L[j])
                lam=np.zeros(len(L));lam[i]=t;lam[j]=1.-t
                proof=_verify(L,D,pad,lam)
                if proof is not None:return BallDecision(-1,'joint_pair_outside',proof[0],proof[1],checks)
        return BallDecision(0,'unresolved',pair_checks=checks)
    from scipy.optimize import minimize
    # Conditional negative-definite squared distance matrix on simplex
    # tangent makes this concave on λ-simplex. Solver only proposes weights.
    n=len(L)
    scale=max(1.,float(np.max(np.abs(L))),float(np.max(D)))
    fun=lambda a:-float(np.sum(a*L)+.5*np.sum((a[:,None]*a[None,:])*D))/scale
    jac=lambda a:-(L+D@a)/scale
    eq={'type':'eq','fun':lambda a:a.sum()-1.,'jac':lambda a:np.ones(n)}
    out=minimize(fun,np.full(n,1./n),jac=jac,bounds=[(0.,1.)]*n,constraints=[eq],method='SLSQP',options={'maxiter':128,'ftol':1e-12})
    proof=_verify(L,D,pad,out.x)if out.success and out.x is not None else None
    if proof is not None:return BallDecision(-1,'joint_dual_outside',proof[0],proof[1],dual_calls=1)
    return BallDecision(0,'unresolved',dual_calls=1)

def partial_ball_query(positive,exclusions,point,*,weights=None,mode='independent',max_pairs=64,tolerance=1e-10):
    """Pure geometry: positive ball intersection minus explicit groups.
    No source pin or fact authority. Aggregate shape cap before proposals.
    """
    if type(positive)is not tuple or len(positive)!=2 or type(exclusions)is not tuple or len(exclusions)>8 or any(type(g)is not tuple or len(g)!=2 for g in exclusions):raise ValueError('bounded explicit ball groups')
    groups=(positive,*exclusions)
    # All shapes/values validated before any solver; total centers bounded.
    sizes=[np.asarray(g[0]).shape for g in groups]
    if any(len(s)!=3 for s in sizes)or sum(s[0]for s in sizes)>32:raise ValueError('aggregate ball inventory cap')
    for c,r in groups:_problem(c,r,point,weights,tolerance)
    results=tuple(partial_ball_membership(c,r,point,weights=weights,mode=mode,max_pairs=max_pairs,tolerance=tolerance)for c,r in groups)
    return min((results[0].state,*(-d.state for d in results[1:]))),results
