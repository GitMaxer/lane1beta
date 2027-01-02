"""Fixed first-view raw repeatability; no second or target input."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .predictive_geometry_uncertainty import group_weights


def repeatability(x):
    """12D rotation-invariant heterogeneity of four nonoverlap 2.5s blocks."""
    a=np.asarray(x,float)
    if a.ndim!=3 or a.shape[1:]!=(200,6)or not np.isfinite(a).all():raise ValueError("finite first 200x6 view required")
    acc=a[:,:,:3];gyro=a[:,:,3:]
    g=acc.mean(1);norm=np.linalg.norm(g,axis=1)
    if np.any(norm<1e-8):raise ValueError("unknown first mean acceleration")
    u=g/norm[:,None]
    aa=acc.reshape(-1,4,50,3);ww=gyro.reshape(-1,4,50,3)
    va=np.einsum('bqtc,bc->bqt',aa,u)
    horizontal=aa-va[:,:,:,None]*u[:,None,None,:]
    d=aa-aa.mean(2,keepdims=True)
    an=np.linalg.norm(aa,axis=3);wn=np.linalg.norm(ww,axis=3)
    f=np.log1p(np.stack([an.std(2),np.sqrt(np.mean(np.sum(d*d,3),2)),np.sqrt(np.mean(np.sum(horizontal*horizontal,3),2)),va.std(2),np.sqrt(np.mean(wn*wn,2)),wn.std(2)],2))
    return np.concatenate([f.std(1),np.mean(abs(np.diff(f,axis=1)),axis=1)],1)


@dataclass(frozen=True)
class CombinedGain:
    mean:np.ndarray
    scale:np.ndarray
    coeff:np.ndarray
    bias:float

    def __post_init__(self):
        a,b,c=(np.array(v,float,copy=True)for v in (self.mean,self.scale,self.coeff))
        if a.shape!=(24,)or b.shape!=(24,)or c.shape!=(24,)or not all(np.isfinite(v).all()for v in (a,b,c))or np.any(b<=0)or not np.isfinite(self.bias):raise ValueError("finite 24D combined model")
        for v in (a,b,c):v.flags.writeable=False
        object.__setattr__(self,"mean",a);object.__setattr__(self,"scale",b);object.__setattr__(self,"coeff",c)

    @property
    def nbytes(self):return self.mean.nbytes+self.scale.nbytes+self.coeff.nbytes+8

    def __call__(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=24 or not np.isfinite(x).all():raise ValueError("finite first-only 24D view")
        return (x-self.mean)/self.scale@self.coeff+self.bias


def fit_combined(x,labels,groups):
    x=np.asarray(x,float);y=np.asarray(labels,float);g=np.asarray(groups)
    if x.shape!=(len(y),24)or y.ndim!=1 or g.shape!=y.shape or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError("FIT label shape")
    w=group_weights(g);m=w@x;s=np.maximum(np.sqrt(w@((x-m)**2)),1e-8);z=(x-m)/s;b=float(w@y)
    c=np.linalg.solve((z*w[:,None]).T@z+.1*np.eye(24),(z*w[:,None]).T@(y-b))
    return CombinedGain(m,s,c,b)
