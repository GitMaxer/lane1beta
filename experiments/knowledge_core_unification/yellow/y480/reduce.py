"""Lineage-preserving same-target convex row certificate; detached only.
Exact proof uses rational arithmetic on actual FP32/64 coordinates. Approximate
certificate uses full-vocabulary pair norm envelope under a frozen stock cap.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
import math
import numpy as np
from scipy.optimize import linprog, minimize

@dataclass(frozen=True)
class Certificate:
    omitted:int; support:tuple; weights:tuple; residual_sq:tuple; residual_bound:float; pair_bound:float; margin_loss:float; kind:str

@dataclass(frozen=True)
class Reduction:
    kept:tuple; certificates:tuple; lineage:tuple; row_sha:tuple; target:tuple; guard:float; cap:float; approximate_loss:float; projector_sha:str; base_guard:float; mode:str


def _f(x):return F(float(x))
def _pair(x):return (x.numerator,x.denominator)
def _unpair(x):return F(*x)
def _norm_sq_exact(x):return sum((z*z for z in x),F(0))

def _upper_sqrt(q):
    if q==0:return 0.
    v=math.sqrt(float(q));
    while _f(v)*_f(v)<q:v=math.nextafter(v,math.inf)
    return v

def _upper_mul(a,b):
    v=a*b
    if not math.isfinite(v):raise ValueError('overflow bound')
    while _f(v)<_f(a)*_f(b):v=math.nextafter(v,math.inf)
    return v

def _upper_add(a,b):
    v=a+b
    if not math.isfinite(v):raise ValueError('overflow bound')
    while _f(v)<_f(a)+_f(b):v=math.nextafter(v,math.inf)
    return v

def _row_sha(row):return sha256(row.tobytes()).hexdigest()
def _matrix_sha(W):
    a=np.ascontiguousarray(W);h=sha256();h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(memoryview(a).cast('B'));return h.hexdigest()
def _require(condition):
    if not condition:raise ValueError('invalid or stale convex certificate')

def _exact_weights(A,x):
    # Solve affine coefficient equations exactly. No rank-only approximation.
    n=len(A);basis={}
    for r in range(A.shape[1]+1):
        q=[F(1)]*(n+1) if r==A.shape[1] else [_f(v) for v in A[:,r]]+[_f(x[r])]
        for k,b in sorted(basis.items()):
            c=q[k]
            if c:q=[u-c*v for u,v in zip(q,b)]
        pivot=next((k for k in range(n) if q[k]),None)
        if pivot is None:
            if q[-1]:return None
            continue
        d=q[pivot];basis[pivot]=[v/d for v in q]
    if len(basis)!=n:return None # LP support is expected affine independent; refuse otherwise
    out=[F(0)]*n
    for k,b in sorted(basis.items(),reverse=True):out[k]=b[-1]-sum((b[j]*out[j] for j in range(k+1,n)),F(0))
    return tuple(out) if all(u>=0 for u in out) and sum(out)==1 else None

def _residual(A,x,w):return tuple(_f(x[j])-sum((_f(A[i,j])*w[i] for i in range(len(w))),F(0)) for j in range(len(x)))

def _pair_bound(W,t,cap):
    # Conservative exact-arithmetic envelope from each full vocab FP column.
    # Compute FP64 squared differences and sums with a roundoff inflation.
    # Since input FP32/FP64 and dimension finite, use order-independent bound
    # via max absolute component, widened for subtraction and addition. A
    # coordinate max per full vocabulary is valid (though not tight).
    d,v=W.shape;w=W[:,t].astype('f8');lo=np.min(W,axis=1).astype('f8');hi=np.max(W,axis=1).astype('f8')
    # Each coordinate maximum exact rational difference from observed min/max.
    q=sum((max(abs(_f(a)-_f(b)),abs(_f(a)-_f(c)))**2 for a,b,c in zip(w,lo,hi)),F(0))
    return _upper_add(_upper_sqrt(q),_upper_mul(_upper_sqrt(F(2)),cap))

def reduce(W,X,y,*,lineage,cap,guard=2e-6,max_approx_loss=0.,qualified=True,mode='hull'):
    W=np.asarray(W);X=np.asarray(X);y=np.asarray(y);lineage=tuple(lineage)
    if type(qualified) is not bool or not qualified:raise ValueError('qualified observed panel required')
    if W.ndim!=2 or X.ndim!=2 or X.shape[1]!=W.shape[0] or len(X)==0 or len(X)!=len(y) or len(lineage)!=len(X) or len(set(lineage))!=len(lineage) or y.dtype.kind not in 'iu' or np.any(y<0) or np.any(y>=W.shape[1]) or X.dtype not in (np.float32,np.float64) or W.dtype not in (np.float32,np.float64) or not np.isfinite(X).all() or (mode!='duplicates' and not np.isfinite(W).all()):raise ValueError('invalid rows/lineage/projector')
    if any(not math.isfinite(v) or v<0 for v in (cap,guard,max_approx_loss)):raise ValueError('invalid cap/guard/loss')
    cap=float(cap);guard=float(guard);max_approx_loss=float(max_approx_loss);n=len(X);kept=set(range(n));pinned=set();cert=[];bounds={}
    if mode not in ('hull','duplicates') or (mode=='duplicates' and max_approx_loss!=0):raise ValueError('reduction mode')
    wsha='exact_geometry_independent' if mode=='duplicates' else _matrix_sha(W)
    if mode=='duplicates':
        first={}
        for i,row in enumerate(X):
            # Canonical signed zero only for numerical equivalence key. Original
            # bytes remain authenticated in row_sha and lineage.
            key=(int(y[i]),_row_sha(np.where(row==0,0,row).astype(X.dtype)))
            j=first.get(key)
            if j is None:first[key]=i;continue
            if not np.array_equal(X[j],row):raise ValueError('duplicate hash collision')
            kept.remove(i);cert.append(Certificate(i,(j,),((1,1),),(0,1),0.,0.,0.,'exact_duplicate'))
        return Reduction(tuple(sorted(kept)),tuple(cert),lineage,tuple(_row_sha(r) for r in X),tuple(map(int,y)),guard,cap,0.,wsha,guard,mode)
    # Duplicate exact rows first, stable earliest kept. Then attempt nontrivial
    # same-target hull support; pin support to maintain final direct proofs.
    for i in range(n-1,-1,-1):
        if i in pinned:continue
        idx=tuple(j for j in sorted(kept) if j!=i and y[j]==y[i]);
        if not idx:continue
        same=next((j for j in idx if np.array_equal(X[j],X[i])),None)
        support=();w=None;kind=''
        if same is not None:support=(same,);w=(F(1),);kind='exact_duplicate'
        else:
            A=X[list(idx)].astype('f8');x=X[i].astype('f8');q=linprog(np.zeros(len(idx)),A_eq=np.concatenate((A.T,np.ones((1,len(idx)))),axis=0),b_eq=np.r_[x,1.],bounds=(0,None),method='highs')
            if q.success:
                js=np.flatnonzero(q.x>1e-10)
                if len(js):
                    support=tuple(idx[j] for j in js);w=_exact_weights(X[list(support)],X[i]);kind='exact_convex'
            if w is None and max_approx_loss>0:
                # Closest single actual row is common in repeated sessions; use
                # deterministic simplex projection only if this cannot qualify.
                t=int(y[i]);pb=bounds[t] if t in bounds else _pair_bound(W,t,cap);bounds[t]=pb;ds=np.linalg.norm(A-x,axis=1);j=int(np.argmin(ds));support=(idx[j],);w=(F(1),);kind='bounded_approx'
                rs=_norm_sq_exact(_residual(X[list(support)],X[i],w));loss=_upper_mul(_upper_sqrt(rs),pb)
                if loss>max_approx_loss:
                    r=minimize(lambda a:.5*np.sum((a@A-x)**2),np.full(len(A),1/len(A)),jac=lambda a:(a@A-x)@A.T,method='SLSQP',bounds=[(0,1)]*len(A),constraints=[{'type':'eq','fun':lambda a:a.sum()-1,'jac':lambda a:np.ones_like(a)}],options={'ftol':1e-14,'maxiter':300})
                    if not r.success:continue
                    js=np.flatnonzero(r.x>1e-10)
                    if not len(js):continue
                    weights=[_f(r.x[j]).limit_denominator(1<<24) for j in js];total=sum(weights)
                    if total<=0:continue
                    w=tuple(z/total for z in weights);support=tuple(idx[j] for j in js)
        if w is None or any(z<0 for z in w) or sum(w)!=1 or not support:continue
        rs=_norm_sq_exact(_residual(X[list(support)],X[i],w));rr=_upper_sqrt(rs)
        if rs:
            if max_approx_loss==0:continue
            t=int(y[i]);pb=bounds[t] if t in bounds else _pair_bound(W,t,cap);bounds[t]=pb;loss=_upper_mul(rr,pb)
            if loss>max_approx_loss:continue
            kind='bounded_approx'
        else:pb=0.;loss=0.;kind='exact_duplicate' if len(support)==1 else 'exact_convex'
        kept.remove(i);pinned.update(support);cert.append(Certificate(i,support,tuple(_pair(z) for z in w),_pair(rs),rr,pb,loss,kind))
    extra=max((c.margin_loss for c in cert),default=0.);return Reduction(tuple(sorted(kept)),tuple(sorted(cert,key=lambda c:c.omitted)),lineage,tuple(_row_sha(r) for r in X),tuple(map(int,y)),_upper_add(guard,extra),cap,extra,wsha,guard,mode)

def verify(W,X,y,r,*,lineage,cap):
    # Verify from raw rows and same frozen W/cap, not trusted certificates.
    X=np.asarray(X);y=np.asarray(y);_require(tuple(lineage)==r.lineage and tuple(_row_sha(q) for q in X)==r.row_sha and tuple(map(int,y))==r.target and cap==r.cap)
    if r.mode=='duplicates':
        _require(r.projector_sha=='exact_geometry_independent' and np.asarray(W).ndim==2 and W.shape[0]==X.shape[1] and np.max(y)<W.shape[1] and all(c.kind=='exact_duplicate' and c.margin_loss==0 for c in r.certificates))
    else:_require(_matrix_sha(W)==r.projector_sha)
    kept=set(r.kept);_require(len(kept)==len(r.kept) and kept<=set(range(len(X))));omitted=set();maxloss=0.;bounds={}
    for c in r.certificates:
        _require(0<=c.omitted<len(X) and c.omitted not in omitted and c.omitted not in kept and c.support and set(c.support)<=kept and all(y[j]==y[c.omitted] for j in c.support))
        w=tuple(_unpair(z) for z in c.weights);_require(len(w)==len(c.support) and all(z>=0 for z in w) and sum(w)==1)
        if c.kind=='exact_duplicate' and len(c.support)==1 and w==(F(1),):
            _require(np.array_equal(X[c.support[0]],X[c.omitted]));rs=F(0)
        else:rs=_norm_sq_exact(_residual(X[list(c.support)],X[c.omitted],w))
        _require(rs==_unpair(c.residual_sq) and _f(c.residual_bound)**2>=rs and c.residual_bound>=0)
        if rs:
            t=int(y[c.omitted]);pb=bounds[t] if t in bounds else _pair_bound(W,t,float(cap));bounds[t]=pb;_require(c.kind=='bounded_approx' and c.pair_bound>=pb and _f(c.margin_loss)>=_f(c.residual_bound)*_f(c.pair_bound))
        else:_require(c.margin_loss==0)
        maxloss=max(maxloss,c.margin_loss);omitted.add(c.omitted)
    _require(kept|omitted==set(range(len(X))) and maxloss==r.approximate_loss and r.guard>=_upper_add(r.base_guard,maxloss))
    return True
