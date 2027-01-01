"""Experimental partial affine isometry on independently witnessed subspace.

Unsupported directions pass unchanged; no evidence claim outside support.
An affine isometry preserves centered distances, not raw origin Gram.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from hashlib import sha256

def freeze(x):
    a=np.asarray(x,dtype='<f8')
    if not np.isfinite(a).all():raise ValueError('finite geometry required')
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)
def pair(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if x.ndim!=2 or x.shape!=y.shape or len(x)<2 or not (np.isfinite(x).all()and np.isfinite(y).all()):
        raise ValueError('paired finite samples required')
    return x,y
def fit_basis(x,y,rank):
    x,y=pair(x,y);xm=x.mean(0);ym=y.mean(0)
    z=np.r_[x-xm,y-ym]
    _,s,v=np.linalg.svd(z,full_matrices=False)
    supported=int(np.sum(s>max(s[0]*1e-6,1e-15)))if len(s)else 0
    if type(rank)!=int or not 1<=rank<=supported:raise ValueError('unsupported rank')
    return xm,ym,v[:rank].T,supported
@dataclass(frozen=True)
class PartialOperator:
    source_mean:np.ndarray
    target_mean:np.ndarray
    basis:np.ndarray
    operator:np.ndarray
    isometric:bool
    def __post_init__(self):
        a,b,q,m=map(freeze,(self.source_mean,self.target_mean,self.basis,self.operator))
        if a.ndim!=1 or a.shape!=b.shape or q.ndim!=2 or q.shape[0]!=len(a)or not q.shape[1]or m.shape!=(q.shape[1],q.shape[1]):
            raise ValueError('operator signature')
        if not np.allclose(q.T@q,np.eye(q.shape[1]),atol=1e-10):raise ValueError('basis not orthogonal')
        if self.isometric and not np.allclose(m.T@m,np.eye(len(m)),atol=1e-10):raise ValueError('partial isometry not orthogonal')
        object.__setattr__(self,'source_mean',a);object.__setattr__(self,'target_mean',b);object.__setattr__(self,'basis',q);object.__setattr__(self,'operator',m)
    @property
    def rank(self):return self.basis.shape[1]
    @property
    def nbytes(self):return sum(x.nbytes for x in (self.source_mean,self.target_mean,self.basis,self.operator))
    def apply(self,x):
        z=np.asarray(x,dtype=float)-self.source_mean
        if z.shape[-1]!=len(self.source_mean)or not np.isfinite(z).all():raise ValueError('source signature')
        return self.target_mean+z+((z@self.basis)@(self.operator-np.eye(self.rank)))@self.basis.T
    def inverse(self):
        if not self.isometric:raise ValueError('nonisometric candidate has no qualified inverse')
        return PartialOperator(self.target_mean,self.source_mean,self.basis,self.operator.T,True)
def fit_partial(x,y,rank,*,isometric=True,lam=.01):
    xm,ym,q,support=fit_basis(x,y,rank);u=(x-xm)@q;v=(y-ym)@q
    if isometric:
        a,_,b=np.linalg.svd(u.T@v);m=a@b
    else:
        z=np.linalg.norm(u)**2/max(len(u),1);m=np.linalg.solve(u.T@u+lam*max(z,1e-15)*np.eye(rank),u.T@v)
    return PartialOperator(xm,ym,q,m,isometric)
def relative(y,p,mean):return float(np.linalg.norm(y-p)/max(np.linalg.norm(y-mean),1e-12))
def gram_distortion(x,y,xm,ym):
    a=x-xm;b=y-ym;g=a@a.T;h=b@b.T
    return float(np.linalg.norm(g-h)/max(np.linalg.norm(g),1e-12))
def qualify(fx,fy,cx,cy,*,isometric=True,min_gain=.05,max_gram=.15):
    fx,fy=pair(fx,fy);cx,cy=pair(cx,cy)
    if fx.shape[1]!=cx.shape[1]:raise ValueError('mismatched calibration geometry')
    keys=lambda x:{sha256(np.ascontiguousarray(v).tobytes()).hexdigest()for v in x}
    if keys(fx)&keys(cx):raise ValueError('FIT/CAL source overlap')
    xm,ym=fx.mean(0),fy.mean(0)
    baseline={'identity':relative(cy,cx,ym),'mean_shift':relative(cy,cx-xm+ym,ym),'target_mean':relative(cy,ym,ym)}
    # Match strongest no-learned-transform baseline.
    ref=min(baseline.values())
    candidates=[]
    for r in (1,2,4,8,12,16,24,32):
      for lam in ((0.,)if isometric else (1e-4,.001,.01,.1,1.)):
        try:m=fit_partial(fx,fy,r,isometric=isometric,lam=lam)
        except ValueError:continue
        err=relative(cy,m.apply(cx),ym);candidates.append((err,r,lam,m))
    g=gram_distortion(cx,cy,xm,ym)
    if not candidates:return None,dict(status='rank_refused',cal_baseline=baseline,cal_gram=g)
    err,r,lam,m=min(candidates,key=lambda q:(q[0],q[1],q[2]))
    status='qualified'
    if isometric and g>max_gram:status='gram_refused'
    elif err>(1-min_gain)*ref:status='gain_refused'
    return m,dict(status=status,cal_baseline=baseline,cal_error=err,rank=r,lam=lam,cal_gram=g,storage_bytes=m.nbytes)
