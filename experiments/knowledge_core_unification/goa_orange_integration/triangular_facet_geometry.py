"""Dyadic simplex subdivision with explicit local orientation and strict bounds."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .prepared_facet_metric import _validate
from .partial_ball_geometry import _problem as _ball_problem
from .mixed_geometry import _simplex_projection
from .region import Region

@dataclass(frozen=True)
class TriangleEnvelope:
    depths:tuple
    codes:tuple
    vertices:np.ndarray=field(init=False,compare=False)
    offset:np.ndarray=field(init=False,compare=False)
    scales:np.ndarray=field(init=False,compare=False)
    logical_bits:int=field(init=False)
    def __post_init__(self):
        if type(self.depths)is not tuple or type(self.codes)is not tuple or not 1<=len(self.depths)==len(self.codes)<=64:raise ValueError('bounded triangle inventory')
        if any(type(d)is not int or not 0<=d<=16 or type(c)is not int or not 0<=c<(1<<(2*d))for d,c in zip(self.depths,self.codes)):raise ValueError('canonical bounded triangle code')
        v=np.eye(3);offs=[];scale=[]
        for d,c in zip(self.depths,self.codes):
            o=np.zeros(3);s=1.
            for k in range(d-1,-1,-1):
                child=(c>>(2*k))&3
                if child<3:o+=s*.5*v[child];s*=.5
                else:o+=s*.5;s*=-.5
            offs.append(o);scale.append(s)
        o=np.asarray(offs);s=np.asarray(scale);verts=o[:,None,:]+s[:,None,None]*v
        def frozen(x):return np.frombuffer(x.tobytes(),dtype=np.float64).reshape(x.shape)
        object.__setattr__(self,'offset',frozen(o));object.__setattr__(self,'scales',frozen(s));object.__setattr__(self,'vertices',frozen(verts))
        object.__setattr__(self,'logical_bits',2*sum(self.depths))

def triangular_envelope(point,depths):
    p=np.asarray(point,dtype=np.float64);k=np.asarray(depths)
    if p.ndim!=2 or p.shape[1]!=3 or not 1<=len(p)<=64 or k.shape!=(len(p),)or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded triadic subdivision')
    known,p=_validate(p)
    if ((k>0)&~known).any():raise ValueError('absent facet cannot be encoded')
    codes=[]
    for q,d in zip(p,k.tolist()):
        if d:q=q/q.sum()
        code=0
        for _ in range(d):
            corners=np.flatnonzero(q>=.5)
            if len(corners):
                child=int(corners[0]);q=q*2;q[child]-=1
            else:child=3;q=1-2*q
            code=(code<<2)|child
        codes.append(code)
    return TriangleEnvelope(tuple(map(int,k)),tuple(codes))

@dataclass(frozen=True)
class TriangleDecision:
    state:int
    logical_bits:int
    linear_lower:tuple
    linear_upper:tuple
    ball_lower:tuple
    ball_upper:tuple
    execution_permitted:bool=field(default=False,init=False)

def triangle_membership(region,centers,radii,envelope,*,weights=None,tolerance=1e-10):
    if type(envelope)is not TriangleEnvelope or type(region)is not Region or region.dim!=2*len(envelope.depths)or not 1<=len(region.lo)<=16:raise ValueError('bounded compatible triangle geometry')
    if not np.isfinite(tolerance)or not 0<=tolerance<=1e-4 or max(np.abs(region.a).max(),np.abs(region.lo).max(),np.abs(region.hi).max())>1e6:raise ValueError('bounded triangle geometry parameters')
    v=envelope.vertices;o=envelope.offset;s=envelope.scales
    c=np.asarray(centers,dtype=np.float64);r=np.asarray(radii,dtype=np.float64)
    _ball_problem(c,r,np.full((len(v),3),np.nan),weights,tolerance)
    w=np.ones(len(v))if weights is None else np.asarray(weights,dtype=np.float64)
    A=region.a.reshape(len(region.lo),-1,2)@_SIMPLEX.T
    z=np.einsum('rfc,fvc->rfv',A,v)
    lm=z.min(-1).sum(-1);lx=z.max(-1).sum(-1)
    absA=np.abs(region.a.reshape(len(region.lo),-1,2))@np.abs(_SIMPLEX).T
    scale=np.maximum(1.,np.max(absA,axis=-1).sum(-1)+np.maximum(np.abs(region.lo),np.abs(region.hi)))
    lpad=(tolerance+4e-10+1024*np.finfo(float).eps)*scale
    lower=np.r_[lm-region.hi,region.lo-lx]-np.r_[lpad,lpad]
    upper=np.r_[lx-region.hi,region.lo-lm]+np.r_[lpad,lpad]
    local=(c-o[None])/s[None,:,None]
    p=o[None]+s[None,:,None]*_simplex_projection(local.reshape(-1,3)).reshape(local.shape)
    delta=p-c;grad=2*delta*w[None,:,None]
    support=np.einsum('rfc,fvc->rfv',grad,v).min(-1)
    lowb=np.sum(delta**2*w[None,:,None],axis=(1,2))+np.sum(support-np.sum(grad*p,axis=-1),axis=-1)-r
    highb=np.sum(np.sum((v[None]-c[:,:,None,:])**2,axis=-1).max(-1)*w,axis=-1)-r
    bpad=(tolerance+4e-10+1024*np.finfo(float).eps)*np.maximum(1.,r+4*w.sum())
    lowb-=bpad;highb+=bpad
    state=-1 if (lower>0).any()or(lowb>0).any()else 1 if (upper<0).all()and(highb<0).all()else 0
    return TriangleDecision(state,envelope.logical_bits,tuple(lower),tuple(upper),tuple(lowb),tuple(highb))

def triangle_allocation(facets,budget,priority):
    if type(facets)is not int or not 1<=facets<=64 or type(budget)is not int or not 0<=budget<=facets*32:raise ValueError('bounded triangle bit budget')
    rank=np.asarray(priority)
    if rank.shape!=(facets,)or rank.dtype.kind not in 'iu' or set(rank)!=set(range(facets)):raise ValueError('explicit priority permutation')
    units=budget//2;k=np.full(facets,units//facets,dtype=np.int64);k[rank[:units%facets]]+=1
    return k
