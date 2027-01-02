"""Small FIT-only numerical read-order model, never a distance estimator authority."""
from dataclasses import dataclass
import numpy as np

def query_upper(q):
    return np.sum(1+np.sum(q*q,axis=-1)-2*q.min(-1),axis=-1)

def design(q,base):
    """q shape N×3×3×3, base shape N×3×3, base index supplied outside."""
    # Actual base-relative features appended by caller; this function is
    # not a source adapter. Known query summary has no suffix value leakage.
    n=len(q)
    if q.shape!=(n,3,3,3)or base.shape!=(n,3,3):raise ValueError('typed fixed local role geometry')
    norms=np.sum(q*q,axis=(2,3));upper=query_upper(q)
    return norms,upper

def features(q,xbase,base):
    if type(base)is not int or not 0<=base<3:raise ValueError('explicit base role')
    q=np.asarray(q,dtype=np.float64);xbase=np.asarray(xbase,dtype=np.float64)
    norms,upper=design(q,xbase)
    dx=np.sum((q[:,base]-xbase)**2,axis=-1)
    f=np.c_[dx,dx.sum(-1),norms,upper]
    if not np.isfinite(f).all():raise ValueError('observed finite roles only')
    return f,upper

def _frozen(x):
    a=np.ascontiguousarray(x,dtype=np.float64)
    return np.frombuffer(a.tobytes(),dtype=np.float64).reshape(a.shape)

@dataclass(frozen=True)
class PriorityModel:
    base:int
    mean:np.ndarray
    scale:np.ndarray
    coefficient:np.ndarray
    def __post_init__(self):
        if self.mean.shape!=(10,)or self.scale.shape!=(10,)or self.coefficient.shape!=(11,3):raise ValueError('fixed priority dimensions')
        for k in ('mean','scale','coefficient'):
            a=_frozen(getattr(self,k))
            if not np.isfinite(a).all():raise ValueError('finite priority parameters')
            object.__setattr__(self,k,a)
    @property
    def numeric_nbytes(self):return self.mean.nbytes+self.scale.nbytes+self.coefficient.nbytes
    def scores(self,q,xbase):
        f,upper=features(q,xbase,self.base)
        z=np.c_[np.ones(len(f)),(f-self.mean)/self.scale]
        return np.clip(z@self.coefficient,0.,1.)*upper

def fit_models(q,x,groups,base,ridges=(.01,.1,1.,10.)):
    q=np.asarray(q,dtype=np.float64);x=np.asarray(x,dtype=np.float64)
    if q.shape!=x.shape or len(q)!=len(groups):raise ValueError('matching source-group role rows')
    f,upper=features(q,x[:,base],base)
    y=np.sum((q-x)**2,axis=(2,3))/np.maximum(upper,1e-12)
    _,inv,count=np.unique(groups,return_inverse=True,return_counts=True)
    w=1./count[inv];w/=w.sum()
    mean=np.average(f,axis=0,weights=w);scale=np.maximum(np.sqrt(np.average((f-mean)**2,axis=0,weights=w)),1e-8)
    z=np.c_[np.ones(len(f)),(f-mean)/scale]
    gram=z.T@(z*w[:,None]);rhs=z.T@(y*w[:,None]);models={}
    for lam in ridges:
        if not np.isfinite(lam)or lam<=0:raise ValueError('positive fixed ridge')
        penalty=np.eye(z.shape[1])*lam;penalty[0,0]=0
        models[str(lam)]=PriorityModel(base,mean,scale,np.linalg.solve(gram+penalty,rhs))
    return models,np.average(y,axis=0,weights=w)

def clairvoyant_calls(q,x,base):
    """Minimum possible reads within G51 complete-winner certificate class.
    Unsupported ties return full count; not an accessible online policy.
    """
    d=np.sum((q-x)**2,axis=(2,3));total=d.sum(-1);winner=int(np.argmin(total));B=d.shape[1]
    calls=B+len(d)+(B-1);threshold=total[winner]
    if np.sum(total==threshold)>1:return None # no strict full winner
    for i in range(len(d)):
        if i==winner:continue
        s=d[i,base]
        if s>threshold:continue
        for v in sorted((d[i,j]for j in range(B)if j!=base),reverse=True):
            calls+=1;s+=v
            if s>threshold:break
    return calls
