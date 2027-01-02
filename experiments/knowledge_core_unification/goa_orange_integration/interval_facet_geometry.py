"""Conservative temporary geometry over explicit quantized simplex intervals."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .region import Region
from .prepared_facet_metric import _validate
from .partial_ball_geometry import _problem as _ball_problem

@dataclass(frozen=True)
class Envelope:
    lo:np.ndarray
    hi:np.ndarray
    logical_bits:int
    def __post_init__(self):
        a,b=np.asarray(self.lo),np.asarray(self.hi)
        if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or not 1<=len(a)<=64:raise ValueError('bounded triadic coordinate intervals')
        a,b=np.array(a,dtype=np.float64,copy=True),np.array(b,dtype=np.float64,copy=True)
        if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or not 1<=len(a)<=64 or not np.isfinite(a).all()or not np.isfinite(b).all()or(a<0).any()or(b>1).any()or(a>b).any():raise ValueError('bounded triadic coordinate intervals')
        if type(self.logical_bits)is not int or not 0<=self.logical_bits<=64*3*24:raise ValueError('bounded logical bit count')
        # A near-simplex coordinate has projection within 1.01e-10 per
        # component of the exact simplex. Widen every interval before
        # optimizing, and charge original-coordinate perturbation separately.
        a=np.maximum(0,a-1.02e-10);b=np.minimum(1,b+1.02e-10)
        if (a.sum(-1)>1+2e-15).any()or(b.sum(-1)<1-2e-15).any():raise ValueError('infeasible interval simplex')
        object.__setattr__(self,'lo',np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape))
        object.__setattr__(self,'hi',np.frombuffer(b.tobytes(),dtype=np.float64).reshape(b.shape))

def quantized_envelope(point,bits):
    p=np.asarray(point,dtype=np.float64);k=np.asarray(bits)
    if p.ndim!=2 or p.shape[1]!=3 or not 1<=len(p)<=64 or k.shape!=(len(p),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>24).any():raise ValueError('explicit bounded bits per facet')
    known,p=_validate(p)
    if ((k>0)&~known).any():raise ValueError('cannot encode absent observed coordinate')
    levels=np.left_shift(1,k.astype(np.int64))[:,None]
    code=np.minimum(levels-1,np.floor(levels*p).astype(np.int64))
    lo=np.where(k[:,None]>0,code/levels,0.)
    hi=np.where(k[:,None]>0,(code+1)/levels,1.)
    return Envelope(lo,hi,int(3*k.sum()))

def _vertex_min(coef,lo,hi):
    # Allocate residual simplex mass greedily to lowest coefficients.
    order=np.argsort(coef,axis=-1,kind='stable')
    c=np.take_along_axis(coef,order,axis=-1)
    cap=np.take_along_axis(np.broadcast_to(hi-lo,coef.shape),order,axis=-1)
    remain=np.maximum(0,1-lo.sum(-1))
    add=np.clip(remain[...,None]-(np.cumsum(cap,axis=-1)-cap),0,cap)
    return np.sum(coef*lo,axis=-1)+np.sum(c*add,axis=-1)

@dataclass(frozen=True)
class IntervalFacetDecision:
    state:int
    linear_lower:tuple
    linear_upper:tuple
    ball_lower:tuple
    ball_upper:tuple
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)

def envelope_membership(region,centers,radii,envelope,*,weights=None,tolerance=1e-10):
    if type(envelope)is not Envelope or type(region)is not Region or region.dim!=2*len(envelope.lo) or not 1<=len(region.lo)<=16:raise ValueError('bounded compatible interval geometry')
    if not np.isfinite(tolerance)or not 0<=tolerance<=1e-4 or max(np.abs(region.a).max(),np.abs(region.lo).max(),np.abs(region.hi).max())>1e6:raise ValueError('bounded interval geometry parameters')
    lo,hi=envelope.lo,envelope.hi
    c=np.asarray(centers,dtype=np.float64);r=np.asarray(radii,dtype=np.float64)
    _ball_problem(c,r,np.full_like(lo,np.nan),weights,tolerance)
    w=np.ones(len(lo))if weights is None else np.asarray(weights,dtype=np.float64)
    A=region.a.reshape(len(region.lo),-1,2)@_SIMPLEX.T
    lm=np.sum(_vertex_min(A,lo,hi),axis=-1)
    lx=-np.sum(_vertex_min(-A,lo,hi),axis=-1)
    # Large cancelling coordinate projections need raw operand scale.
    absA=np.abs(region.a.reshape(len(region.lo),-1,2))@np.abs(_SIMPLEX).T
    scale=np.maximum(1.,np.max(absA,axis=-1).sum(-1)+np.maximum(np.abs(region.lo),np.abs(region.hi)))
    lpad=(tolerance+4e-10+1024*np.finfo(float).eps)*scale
    lower=np.r_[lm-region.hi,region.lo-lx]-np.r_[lpad,lpad]
    upper=np.r_[lx-region.hi,region.lo-lm]+np.r_[lpad,lpad]
    # Feasible projection proposal via bounded bisection. The tangent at
    # any point is valid; solver convergence is never authority.
    left=np.min(c-hi,axis=-1);right=np.max(c-lo,axis=-1)
    for _ in range(32):
        mid=(left+right)*.5
        p=np.clip(c-mid[...,None],lo,hi)
        over=p.sum(-1)>1
        left=np.where(over,mid,left);right=np.where(over,right,mid)
    p=np.clip(c-((left+right)*.5)[...,None],lo,hi)
    delta=p-c;grad=2*delta*w[None,:,None]
    lowerb=np.sum(delta**2*w[None,:,None],axis=(1,2))+np.sum(_vertex_min(grad,lo,hi)-np.sum(grad*p,axis=-1),axis=-1)-r
    # Coordinate-wise maximum is conservative (not all extrema need coexist).
    upperb=np.sum(np.maximum((lo-c)**2,(hi-c)**2)*w[None,:,None],axis=(1,2))-r
    bpad=(tolerance+4e-10+1024*np.finfo(float).eps)*np.maximum(1.,r+4*w.sum())
    lowerb-=bpad;upperb+=bpad
    state=-1 if (lower>0).any()or(lowerb>0).any()else 1 if (upper<0).all()and(upperb<0).all()else 0
    return IntervalFacetDecision(state,tuple(lower),tuple(upper),tuple(lowerb),tuple(upperb),envelope.logical_bits)

def allocation(facets,budget,priority,*,strategy='uniform'):
    if type(facets)is not int or not 1<=facets<=64 or type(budget)is not int or not 0<=budget<=facets*3*8 or budget%3 or strategy not in ('uniform','concentrated'):raise ValueError('bounded scalar bit budget')
    rank=np.asarray(priority)
    if rank.shape!=(facets,)or rank.dtype.kind not in 'iu' or set(rank)!=set(range(facets)):raise ValueError('explicit priority permutation')
    units=budget//3;k=np.zeros(facets,dtype=np.int64)
    if strategy=='uniform':
        k[:]=units//facets;k[rank[:units%facets]]+=1
    else:
        k[rank[:units//8]]=8
        if units%8:k[rank[units//8]]=units%8
    return k
