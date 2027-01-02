"""Conservative oriented-region membership on partial product-simplex coordinates.

An LP is only a numerical proposal for a nonnegative convex combination
of violation rows. Positive dual lower bound is independently recomputed
over actual simplex vertices, with conservative floating margin; no
solver status or unknown completion is used as evidence.
"""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .region import Region,QueryRegion
from .prepared_facet_metric import _validate

@dataclass(frozen=True)
class PartialConstraintDecision:
    state:int  # 1 all completions strictly inside, -1 none, 0 unknown/boundary
    method:str
    certificate_weights:tuple=()
    certified_lower:float|None=None
    pair_checks:int=0
    dual_calls:int=0
    execution_permitted:bool=field(default=False,init=False)

def _problem(region,weights,tolerance):
    if type(region)is not Region or region.dim%2 or not 1<=region.dim//2<=64 or not 1<=len(region.lo)<=32:raise ValueError('bounded oriented simplex region required')
    if not np.isfinite(tolerance)or not 0<=tolerance<=1e-4:raise ValueError('bounded geometric tolerance')
    if np.max(np.abs(region.a))>1e6 or np.max(np.abs(region.lo))>1e6 or np.max(np.abs(region.hi))>1e6:raise ValueError('bounded geometric coefficients')
    p=np.asarray(weights,dtype=np.float64)
    if p.shape!=(region.dim//2,3):raise ValueError('one explicit triadic facet per chart plane')
    known,p=_validate(p)
    A=region.a.reshape(len(region.lo),-1,2)@_SIMPLEX.T
    # Compute known coordinates in the actual chart first, just as
    # stock cross_space does. Expanding A·vertices before multiplying
    # a symmetric probability vector can lose a tiny cancelled coordinate
    # with large normals; then falsely classify a near-zero constraint.
    coords=p@_SIMPLEX # missing rows already zero, not a completion
    base=(coords.reshape(1,-1)@region.a.T)[0]
    offset=np.r_[base-region.hi,region.lo-base]
    coeff=np.concatenate((A[:,~known,:],-A[:,~known,:]),axis=0)
    # Bound the existing stock Region.membership tolerance on EVERY
    # possible completion: |x| @ |A| + max(|lo|,|hi|). For a known facet
    # use its actual chart coordinate; on a missing simplex plane the
    # convex weighted absolute-coordinate sum is maximized at a vertex.
    Aabs=np.abs(region.a.reshape(len(region.lo),-1,2))
    known_scale=np.sum(Aabs[:,known,:]*np.abs(coords[None,known,:]),axis=(1,2))
    missing_scale=np.max(Aabs[:,~known,:]@np.abs(_SIMPLEX).T,axis=-1).sum(-1)
    bounds=np.maximum(np.abs(region.lo),np.abs(region.hi))
    stock_scale=np.maximum(1.,known_scale+missing_scale+bounds)
    # Separate arithmetic pad uses absolute projection operands for known
    # rows even when their actual coordinate cancels. Missing worst-case
    # vertex operands already charged. This covers the full coordinate
    # and weighted dual-row summation at the bounded shapes.
    known_operand=p[known]@np.abs(_SIMPLEX)
    arithmetic_known=np.sum(Aabs[:,known,:]*known_operand[None,:,:],axis=(1,2))
    arithmetic_scale=np.maximum(1.,arithmetic_known+missing_scale+bounds)
    pad=tolerance*stock_scale+1024*np.finfo(np.float64).eps*arithmetic_scale
    margin=np.r_[pad,pad]
    return offset,coeff,margin

def _certificate(offset,coeff,margin,weights):
    w=np.asarray(weights,dtype=np.float64)
    if w.shape!=offset.shape or not np.isfinite(w).all()or(w<0).any():return None
    with np.errstate(over='ignore',invalid='ignore'):total=float(w.sum())
    if not np.isfinite(total)or total<=0:return None
    w=w/total
    # Pure explicit linear minimization on each simplex, no reconstructed
    # coordinate. Fixed order sums; conservative numeric pad.
    c=np.sum(w[:,None,None]*coeff,axis=0)
    raw=float(np.sum(w*offset)+np.sum(np.min(c,axis=-1)))
    lower=raw-float(np.max(margin))
    return (tuple(map(float,w)),float(lower))if lower>0. else None

def _pair_proposal(a,b,oa,ob):
    # max over t of concave piecewise-linear sum of per-facet vertex minima.
    slopes=a-b
    breaks=[0.,1.]
    for i,j in ((0,1),(0,2),(1,2)):
        den=slopes[:,i]-slopes[:,j];num=b[:,j]-b[:,i]
        with np.errstate(divide='ignore',invalid='ignore'):
            v=np.divide(num,den,out=np.full_like(num,np.nan),where=den!=0)
        breaks.extend(v[np.isfinite(v)&(v>0)&(v<1)].tolist())
    t=np.array(breaks,dtype=np.float64)
    c=b[None]+t[:,None,None]*slopes[None]
    score=ob+t*(oa-ob)+np.min(c,axis=-1).sum(-1)
    return float(t[int(np.argmax(score))])

def _dual_proposal(offset,coeff):
    from scipy.optimize import linprog
    nr,nu=coeff.shape[:2]
    # maximize offset·λ + Σ s_j; s_j <= Σ λ_i c_ijv.
    # Variables λ on simplex and unconstrained per-facet scalar s.
    obj=-np.r_[offset,np.ones(nu)]
    A=np.zeros((nu*3,nr+nu))
    A[:,:nr]=-coeff.transpose(1,2,0).reshape(nu*3,nr)
    A[np.arange(nu*3),nr+np.repeat(np.arange(nu),3)]=1.
    eq=np.zeros((1,nr+nu));eq[0,:nr]=1.
    out=linprog(obj,A_ub=A,b_ub=np.zeros(nu*3),A_eq=eq,b_eq=[1.],bounds=[(0.,1.)]*nr+[(None,None)]*nu,method='highs',options={'maxiter':2048,'time_limit':1.})
    return out.x[:nr]if out.success and out.x is not None else None

def partial_membership(region,weights,*,mode='independent',max_pairs=28,top_rows=8,tolerance=1e-10):
    if mode not in ('independent','pair','dual')or type(max_pairs)is not int or not 0<=max_pairs<=256 or type(top_rows)is not int or not 2<=top_rows<=16:raise ValueError('bounded joint certificate policy')
    offset,c,margin=_problem(region,weights,tolerance)
    if c.shape[1]==0:
        # Exact stock complete behavior, including asymmetric large bounds
        # and its numerical ambiguity band. No solver or invented proof.
        x=(np.asarray(weights,dtype=np.float64)@_SIMPLEX).reshape(1,-1)
        return PartialConstraintDecision(int(region.membership(x,tolerance=tolerance)[0]),'stock_complete')
    low=offset+np.min(c,axis=-1).sum(-1)
    high=offset+np.max(c,axis=-1).sum(-1)
    i=int(np.argmax(low-margin))
    if low[i]>margin[i]:
        w=np.zeros(len(low));w[i]=1.
        # Row-specific pad sufficient for the single-row proof.
        return PartialConstraintDecision(-1,'independent_outside',tuple(w.tolist()),float(low[i]-margin[i]))
    if np.all(high < -margin):return PartialConstraintDecision(1,'all_completions_inside')
    if mode=='independent'or c.shape[1]==0:return PartialConstraintDecision(0,'unresolved')
    if mode=='pair':
        order=np.argsort(-(low-margin),kind='stable')[:top_rows];checks=0
        for a,j in enumerate(order):
            for k in order[a+1:]:
                if checks>=max_pairs:return PartialConstraintDecision(0,'pair_budget_unresolved',pair_checks=checks)
                checks+=1;t=_pair_proposal(c[j],c[k],offset[j],offset[k])
                w=np.zeros(len(low));w[j]=t;w[k]=1-t
                proof=_certificate(offset,c,margin,w)
                if proof is not None:
                    return PartialConstraintDecision(-1,'joint_pair_outside',proof[0],proof[1],checks)
        return PartialConstraintDecision(0,'unresolved',pair_checks=checks)
    w=_dual_proposal(offset,c)
    proof=None if w is None else _certificate(offset,c,margin,w)
    if proof is not None:return PartialConstraintDecision(-1,'joint_dual_outside',proof[0],proof[1],dual_calls=1)
    return PartialConstraintDecision(0,'unresolved',dual_calls=1)

def partial_query_membership(query,weights,*,chart,source_versions,mode='independent',max_pairs=28,top_rows=8,tolerance=1e-10):
    """Pure tri-state positive intersection and explicit exclusions.
    Caller-supplied pin dict does not establish HKB current source truth.
    """
    if type(query)is not QueryRegion or query.positive.chart!=chart or any(source_versions.get(p.source)!=p.version for p in query.pins):
        raise ValueError('foreign or stale declared region')
    regions=(query.positive,*query.exclusions)
    if len(regions)>9 or sum(len(r.lo)for r in regions)>32:raise ValueError('bounded aggregate region inventory')
    if any(type(r)is not Region or r.dim%2 or not 1<=r.dim//2<=64 or not 1<=len(r.lo)<=32 or np.max(np.abs(r.a))>1e6 or np.max(np.abs(r.lo))>1e6 or np.max(np.abs(r.hi))>1e6 for r in regions):raise ValueError('bounded aggregate region coefficients')
    decisions=tuple(partial_membership(r,weights,mode=mode,max_pairs=max_pairs,top_rows=top_rows,tolerance=tolerance)for r in regions)
    state=min((decisions[0].state,*(-d.state for d in decisions[1:])))
    return state,decisions
