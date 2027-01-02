"""Conservative nonlinear conjunction over an explicit common simplex cell.

Bounded subdivision refines the *domain*, not observed precision. Every child
is admissible; no target or missing coordinate is reconstructed. Reuses G81
periodic cosine bound and G85 conservative affine phase-image convention.
"""
from collections import deque
from dataclasses import dataclass,field
from time import perf_counter
import numpy as np
from .cross_space import _SIMPLEX
from ..goa_orange_integration.triangular_facet_geometry import TriangleEnvelope
from ..goa_orange_integration.current_phase_image import PhaseBasis
from ..goa_orange_integration.phase_arc_geometry import _cos_interval,TURN_PAD,SCORE_PAD

def _frozen(x):
    a=np.asarray(x,dtype='<f8');return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)

@dataclass(frozen=True,eq=False)
class PhasePredicate:
    left:PhaseBasis
    query:np.ndarray
    threshold:float
    sense:int=1 # >= threshold if +1, <= threshold if -1
    right:PhaseBasis|None=None
    weights:np.ndarray|None=None
    def __post_init__(self):
        if type(self.left)is not PhaseBasis or self.right is not None and (type(self.right)is not PhaseBasis or self.right.matrix.shape!=self.left.matrix.shape):raise ValueError('explicit compatible phase basis')
        p=len(self.left.bias);q=np.asarray(self.query,float);w=np.ones(p)if self.weights is None else np.asarray(self.weights,float)
        if q.shape!=(p,)or not np.isfinite(q).all()or (abs(q)>1e3).any()or w.shape!=(p,)or not np.isfinite(w).all()or (w<0).any()or(w>1e6).any()or not np.any(w>0)or type(self.sense)is not int or self.sense not in (-1,1)or not np.isfinite(self.threshold)or not -1<=self.threshold<=1:raise ValueError('bounded phase query/weights/threshold')
        object.__setattr__(self,'query',_frozen(q));object.__setattr__(self,'weights',_frozen(w/w.sum()));object.__setattr__(self,'threshold',float(self.threshold))

@dataclass(frozen=True,eq=False)
class _Prepared:
    coef:np.ndarray # predicates×planes×facets×3; exact dyadic barycentric domain
    bias:np.ndarray
    pad:np.ndarray
    weight:np.ndarray
    sense:np.ndarray
    threshold:np.ndarray

def _prepare(predicates,facets):
    if type(predicates)is not tuple or not 1<=len(predicates)<=8 or any(type(p)is not PhasePredicate for p in predicates):raise ValueError('explicit bounded conjunction')
    shape=predicates[0].left.matrix.shape
    if shape[1]!=2*facets or any(p.left.matrix.shape!=shape for p in predicates):raise ValueError('compatible source phase dimensions')
    M=[];B=[];P=[]
    for p in predicates:
        a=p.left.matrix;b=p.left.bias-p.query
        scale=abs(a).sum(1)+abs(p.left.bias)+abs(p.query)
        if p.right is not None:
            a=a-p.right.matrix;b=b-p.right.bias;scale+=abs(p.right.matrix).sum(1)+abs(p.right.bias)
        M.append(a.reshape(shape[0],facets,2)@_SIMPLEX.T);B.append(b);P.append((4e-10+2048*np.finfo(float).eps)*np.maximum(1.,scale))
    return _Prepared(*map(_frozen,(M,B,P,[p.weights for p in predicates],[p.sense for p in predicates],[p.sense*p.threshold for p in predicates])))

def _scores(lo,hi,w):
    # G85 phase-image lifted interval, G81 periodic interval arithmetic.
    pad=TURN_PAD+64*np.finfo(float).eps*np.maximum(1.,np.maximum(abs(lo),abs(hi)))
    center=np.remainder((lo+hi)*.5,1.);radius=np.minimum(.5,(hi-lo)*.5+pad)
    a,b=_cos_interval(center,radius)
    return np.maximum(-1.,np.sum(a*w,axis=-1)-SCORE_PAD),np.minimum(1.,np.sum(b*w,axis=-1)+SCORE_PAD)

def _status(a,b,sense,threshold):
    l=np.where(sense>0,a,-b);h=np.where(sense>0,b,-a)
    # Strict lower/upper outward score. A rounding-boundary interval
    # remains undecided, never falsely classified.
    return np.where(np.any(h<threshold,axis=-1),-1,np.where(np.all(l>=threshold,axis=-1),1,0))

def _extrema(prepared,vertices):
    # vertices: N×facets×3 vertices×3 barycentric coordinates.
    z=np.einsum('rpfb,nfvb->nrpfv',prepared.coef,vertices,optimize=False)
    return z.min(-1),z.max(-1)

def _bound_extrema(q,lo,hi,active=False):
    a,b=_scores(lo.sum(-1)+q.bias-q.pad,hi.sum(-1)+q.bias+q.pad,q.weight)
    mask=np.where(q.sense>0,a,-b)<q.threshold if active else np.ones(a.shape,bool)
    variation=np.sum((hi-lo)*q.weight[None,:,:,None]*mask[:,:,None,None],axis=(1,2))
    return a,b,variation,_status(a,b,q.sense,q.threshold)

def _bounds(prepared,vertices):
    return _bound_extrema(prepared,*_extrema(prepared,vertices))

def independent_bounds(envelope,predicates):
    if type(envelope)is not TriangleEnvelope:raise ValueError('explicit source cell')
    q=_prepare(predicates,len(envelope.depths));V=envelope.vertices
    def bound(basis):
        M=basis.matrix.reshape(len(basis.bias),len(V),2)@_SIMPLEX.T;z=np.einsum('pfb,fvb->pfv',M,V);pad=(4e-10+2048*np.finfo(float).eps)*np.maximum(1.,abs(basis.matrix).sum(1)+abs(basis.bias))
        return z.min(-1).sum(-1)+basis.bias-pad,z.max(-1).sum(-1)+basis.bias+pad
    low=[];high=[]
    for p in predicates:
        l,h=bound(p.left)
        if p.right is not None:
            rl,rh=bound(p.right);l=l-rh;h=h-rl
        l=l-p.query-q.pad[len(low)];h=h-p.query+q.pad[len(low)]
        low.append(l);high.append(h)
    a,b=_scores(np.asarray(low),np.asarray(high),q.weight)
    return tuple(map(float,a)),tuple(map(float,b)),int(_status(a,b,q.sense,q.threshold))

def _children(V,f):
    # Exact dyadic bisection. Four subtriangles cover parent without
    # introducing any observed point; all vertices remain barycentric.
    a,b,c=V[f];ab=(a+b)*.5;ac=(a+c)*.5;bc=(b+c)*.5
    vv=np.repeat(V[None,:,:,:],4,axis=0);vv[:,f]=np.asarray(((a,ab,ac),(ab,b,bc),(ac,bc,c),(ab,ac,bc)))
    return vv

@dataclass(frozen=True)
class SubdivisionDecision:
    status:str
    logical_bits:int
    evaluated_nodes:int
    split_nodes:int
    all_leaves:int
    none_leaves:int
    unresolved_leaves:int
    peak_frontier:int
    frontier_bytes:int
    stopped:str
    elapsed_ms:float=field(compare=False)
    execution_permitted:bool=field(default=False,init=False)

def refine_phase_constraints(envelope,predicates,*,caps=(1,17,65),cached=False,active=False):
    if type(envelope)is not TriangleEnvelope or type(caps)is not tuple or not caps or any(type(v)is not int or not 1<=v<=257 or (v-1)%4 for v in caps)or tuple(sorted(set(caps)))!=caps:raise ValueError('explicit bounded subdivision policy')
    if type(cached)is not bool or type(active)is not bool:raise ValueError('explicit subdivision strategy')
    start=perf_counter();q=_prepare(predicates,len(envelope.depths));V=envelope.vertices;lo,hi=_extrema(q,V[None]);a,b,var,state=_bound_extrema(q,lo,hi,active);state=int(state[0]);F=len(V);nodes=1;splits=allc=nonec=0;front=deque();blocked=0
    extbytes=lo[0].nbytes+hi[0].nbytes if cached else 0
    if state==1:allc=1
    elif state==-1:nonec=1
    else:front.append((V,var[0],tuple(0 for _ in range(F)),lo[0]if cached else None,hi[0]if cached else None))
    peak=len(front);out=[]
    for cap in caps:
        while front and not(allc and nonec)and nodes+4<=cap:
            vv,variation,depth,parentlo,parenthi=front.popleft()
            available=np.asarray(depth)<16 # exact dyadic coordinates depth<=32
            if not np.any(available):blocked+=1;continue
            f=int(np.argmax(np.where(available,variation,-np.inf)));child=_children(vv,f);d=list(depth);d[f]+=1;d=tuple(d)
            if cached:
                l=np.repeat(parentlo[None],4,axis=0);h=np.repeat(parenthi[None],4,axis=0)
                z=np.einsum('rpb,nvb->nrpv',q.coef[:,:,f,:],child[:,f],optimize=False)
                l[:,:,:,f]=z.min(-1);h[:,:,:,f]=z.max(-1)
            else:l,h=_extrema(q,child)
            _,_,v,st=_bound_extrema(q,l,h,active);nodes+=4;splits+=1
            for i,k in enumerate(st):
                if k==1:allc+=1
                elif k==-1:nonec+=1
                else:front.append((child[i].copy(),v[i].copy(),d,l[i].copy()if cached else None,h[i].copy()if cached else None))
            peak=max(peak,len(front))
        unresolved=len(front)+blocked
        state='all_satisfy'if allc and not nonec and not unresolved else 'none_satisfy'if nonec and not allc and not unresolved else 'unresolved'
        stop='certified'if state!='unresolved'else 'mixed_proven_subdomains'if allc and nonec else 'depth_cap'if not front else 'node_cap'
        out.append(SubdivisionDecision(state,envelope.logical_bits,nodes,splits,allc,nonec,unresolved,peak,peak*(V.nbytes+F*8+F*8+extbytes),stop,1000*(perf_counter()-start)))
    return tuple(out)

def evaluate_point(point,predicates):
    x=np.asarray(point,float)
    if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('explicit observed tangent point')
    results=[]
    for p in predicates:
        v=p.left.matrix@x+p.left.bias-p.query
        if p.right is not None:v-=p.right.matrix@x+p.right.bias
        score=float(p.weights@np.cos(2*np.pi*np.remainder(v,1.)))
        results.append(p.sense*(score-p.threshold)>=0)
    return all(results)
