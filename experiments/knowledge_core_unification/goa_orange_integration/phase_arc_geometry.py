"""Experimental unit-complex C geometry; no ZAP/native source authority."""
from dataclasses import dataclass,field
from functools import lru_cache
import numpy as np
TAU=2*np.pi
TURN_PAD=2e-10
SCORE_PAD=2e-9

def _frozen(x):
    return np.frombuffer(x.tobytes(),dtype=np.float64).reshape(x.shape)

@dataclass(frozen=True,eq=False)
class PhaseArcs:
    center:np.ndarray=field(compare=False)
    radius:np.ndarray=field(compare=False)
    logical_bits:int
    execution_permitted:bool=field(default=False,init=False)
    def __post_init__(self):
        c=np.asarray(self.center);r=np.asarray(self.radius)
        if c.ndim!=1 or c.shape!=r.shape or not 1<=len(c)<=256:raise ValueError('bounded circular planes')
        c=np.asarray(c,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
        if not np.isfinite(c).all()or not np.isfinite(r).all()or(np.abs(c)>1e6).any()or(r<0).any()or(r>.5).any():raise ValueError('bounded circular domains')
        if type(self.logical_bits)is not int or not 0<=self.logical_bits<=8192:raise ValueError('bounded phase bit count')
        center=np.remainder(c,1.);center=np.where(center>=1.,0.,center)
        object.__setattr__(self,'center',_frozen(center))
        object.__setattr__(self,'radius',_frozen(r.copy()))

def phase_cell(turns,bits):
    p=np.asarray(turns);k=np.asarray(bits)
    if p.ndim!=1 or not 1<=len(p)<=256 or k.shape!=p.shape or k.dtype.kind not in 'iu' or (k<0).any()or(k>16).any():raise ValueError('bounded phase precision')
    p=np.asarray(p,dtype=np.float64);known=np.isfinite(p)
    if np.isinf(p).any() or (np.abs(p[known])>1e6).any()or((k>0)&~known).any():raise ValueError('unknown phase cannot have positive precision')
    p=np.remainder(np.where(known,p,0.),1.);L=np.left_shift(1,k.astype(np.int64));code=np.minimum(L-1,np.floor(p*L).astype(np.int64))
    return PhaseArcs((code+.5)/L,np.minimum(.5,.5/L+TURN_PAD),int(k.sum()))

def exact_phase(turns):
    p=np.asarray(turns,dtype=np.float64)
    if p.ndim!=1 or not 1<=len(p)<=256 or not np.isfinite(p).all() or (np.abs(p)>1e6).any():raise ValueError('bounded exact observed phase')
    return PhaseArcs(p,np.zeros(len(p)),0)

def bind_arcs(a,b,*,inverse=False):
    if type(a)is not PhaseArcs or type(b)is not PhaseArcs or a.center.shape!=b.center.shape or type(inverse)is not bool:raise ValueError('compatible explicit phase domains')
    # Both domains independent unless a future exact lineage contract says
    # otherwise; even same object is not automatically cancellation proof.
    return PhaseArcs(a.center-b.center if inverse else a.center+b.center,np.minimum(.5,a.radius+b.radius+TURN_PAD),a.logical_bits+b.logical_bits)

def _cos_interval(center,radius):
    dist=np.abs(np.remainder(center+.5,1.)-.5)
    low=np.cos(TAU*np.minimum(.5,dist+radius))
    high=np.cos(TAU*np.maximum(0.,dist-radius))
    return np.maximum(-1.,low-SCORE_PAD),np.minimum(1.,high+SCORE_PAD)

def _weights(weights,n):
    w=np.ones(n)if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=(n,)or not np.isfinite(w).all()or(w<0).any()or(w>1e6).any()or not np.any(w>0):raise ValueError('bounded nonnegative phase weights')
    return w/w.sum()

@dataclass(frozen=True)
class ResonanceInterval:
    lower:float
    upper:float
    execution_permitted:bool=field(default=False,init=False)
    def __post_init__(self):
        if any(isinstance(v,(bool,np.bool_))or not isinstance(v,(int,float,np.floating,np.integer))or not np.isfinite(v)for v in (self.lower,self.upper))or not -1<=self.lower<=self.upper<=1:raise ValueError('bounded ordered resonance interval')
        object.__setattr__(self,'lower',float(self.lower));object.__setattr__(self,'upper',float(self.upper))

def resonance_bounds(a,b,*,weights=None):
    if type(a)is not PhaseArcs or type(b)is not PhaseArcs or a.center.shape!=b.center.shape:raise ValueError('compatible explicit phase domains')
    w=_weights(weights,len(a.center));lo,hi=_cos_interval(a.center-b.center,np.minimum(.5,a.radius+b.radius+TURN_PAD))
    return ResonanceInterval(max(-1.,float(w@lo)-SCORE_PAD),min(1.,float(w@hi)+SCORE_PAD))

def strict_rank(a,b):
    if type(a)is not ResonanceInterval or type(b)is not ResonanceInterval:raise ValueError('explicit resonance intervals')
    return 1 if a.lower>b.upper else -1 if b.lower>a.upper else 0

def _cartesian_codes(turns,bits):
    p=np.asarray(turns,dtype=np.float64)
    if p.ndim!=1 or not 1<=len(p)<=256 or not np.isfinite(p).all() or (np.abs(p)>1e6).any()or type(bits)is not int or not 1<=bits<=8:raise ValueError('bounded Cartesian domain')
    p=np.remainder(p,1.);L=1<<bits
    x=np.stack((np.cos(TAU*p),np.sin(TAU*p)),axis=-1)
    code=np.minimum(L-1,np.maximum(0,np.floor((x+1)*.5*L).astype(np.int64)))
    return code,L

def cartesian_box_bounds(query,turns,bits,*,weights=None):
    q=np.asarray(query,dtype=np.float64)
    code,L=_cartesian_codes(turns,bits)
    if q.shape!=(len(code),)or not np.isfinite(q).all()or(np.abs(q)>1e6).any():raise ValueError('bounded exact query phase')
    w=_weights(weights,len(q));u=np.stack((np.cos(TAU*np.remainder(q,1.)),np.sin(TAU*np.remainder(q,1.))),axis=-1)
    lo=np.maximum(-1.,2*code/L-1-SCORE_PAD);hi=np.minimum(1.,2*(code+1)/L-1+SCORE_PAD)
    z0=u*lo;z1=u*hi
    return ResonanceInterval(max(-1.,float(w@np.maximum(-1.,np.minimum(z0,z1).sum(-1)))-SCORE_PAD),min(1.,float(w@np.minimum(1.,np.maximum(z0,z1).sum(-1)))+SCORE_PAD))

@lru_cache(maxsize=16384)
def _circle_box_arcs(i,j,L):
    # Exact feasible closed circular intervals from coordinate boundaries,
    # widened for floating conversion. No learned target geometry.
    lo=np.maximum(-1.,2*np.array([i,j])/L-1-SCORE_PAD);hi=np.minimum(1.,2*(np.array([i,j])+1)/L-1+SCORE_PAD)
    cuts=[0.,1.]
    for x in (lo[0],hi[0]):
        a=float(np.arccos(x)/TAU);cuts.extend((a,1-a))
    for y in (lo[1],hi[1]):
        a=float(np.arcsin(y)/TAU);cuts.extend((a%1,(.5-a)%1))
    cuts=sorted(set(cuts));arcs=[]
    def inside(t):
        xy=np.array([np.cos(TAU*t),np.sin(TAU*t)])
        return bool((xy>=lo-SCORE_PAD).all()and(xy<=hi+SCORE_PAD).all())
    for a,b in zip(cuts,cuts[1:]):
        if inside((a+b)*.5):arcs.append(((a+b)*.5,min(.5,(b-a)*.5+TURN_PAD)))
    for a in cuts:
        if inside(a):arcs.append((a%1,TURN_PAD))
    # A numerical corner that cannot be classified must fall back, never
    # accidentally exclude all phases in a valid observed source cell.
    return tuple(arcs) if arcs else ((0.,.5),)

def circle_box_bounds(query,turns,bits,*,weights=None):
    q=np.asarray(query,dtype=np.float64);code,L=_cartesian_codes(turns,bits)
    if q.shape!=(len(code),)or not np.isfinite(q).all()or(np.abs(q)>1e6).any():raise ValueError('bounded exact query phase')
    w=_weights(weights,len(q));lo=[];hi=[]
    for phase,(i,j)in zip(np.remainder(q,1.),code):
        arcs=np.asarray(_circle_box_arcs(int(i),int(j),L));a,b=_cos_interval(phase-arcs[:,0],arcs[:,1])
        lo.append(float(a.min()));hi.append(float(b.max()))
    return ResonanceInterval(max(-1.,float(w@lo)-SCORE_PAD),min(1.,float(w@hi)+SCORE_PAD))
