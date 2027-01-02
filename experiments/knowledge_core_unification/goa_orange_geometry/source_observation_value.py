"""Explicit staged observed views; source-only scheduling, no target access."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


class SourceWindowBank:
    """One first and one optional measured second view per explicit slot."""
    def __init__(self,windows):
        w=np.asarray(windows,float)
        if w.ndim!=3 or w.shape[1:]!=(2,12) or not np.isfinite(w[:,0,:]).all():raise ValueError("two source views, finite first")
        self.__first=np.array(w[:,0,:],copy=True)
        self.__second=np.array(w[:,1,:],copy=True) # inventory not policy exposure
        self.__first_seen=np.zeros(len(w),bool);self.__second_seen=np.zeros(len(w),bool)

    def first(self):
        if self.__first_seen.any():raise ValueError("first views already acquired")
        self.__first_seen[:]=True
        return self.__first.copy()

    def second(self,indices):
        i=np.asarray(indices)
        if i.ndim!=1 or not np.issubdtype(i.dtype,np.integer) or np.any(i<0) or np.any(i>=len(self.__second_seen)) or len(np.unique(i))!=len(i):raise ValueError("unique integer slots")
        if not np.all(self.__first_seen[i]) or np.any(self.__second_seen[i]):raise ValueError("requires acquired first, no duplicate second")
        v=self.__second[i]
        if not np.isfinite(v).all():raise ValueError("missing measured second")
        self.__second_seen[i]=True
        return v.copy()

    @property
    def counts(self):return int(self.__first_seen.sum()),int(self.__second_seen.sum())

    @property
    def acquired(self):return np.flatnonzero(self.__second_seen)


def top_slots(priority,k):
    p=np.asarray(priority,float)
    if p.ndim!=1 or not np.isfinite(p).all() or not isinstance(k,(int,np.integer)) or not 0<=k<=len(p):raise ValueError("valid source-only acquisition budget")
    return np.lexsort((np.arange(len(p)),-p))[:k]


@dataclass(frozen=True)
class SourceRiskModel:
    mean:np.ndarray
    scale:np.ndarray
    coeff:np.ndarray
    bias:float
    nonnegative:bool=False

    def __post_init__(self):
        a,b,c=(np.array(v,float,copy=True)for v in (self.mean,self.scale,self.coeff))
        if a.shape!=(12,)or b.shape!=(12,)or c.shape!=(12,)or not all(np.isfinite(v).all()for v in (a,b,c))or np.any(b<=0)or not np.isfinite(self.bias):raise ValueError("finite source model")
        for v in (a,b,c):v.flags.writeable=False
        object.__setattr__(self,"mean",a);object.__setattr__(self,"scale",b);object.__setattr__(self,"coeff",c)

    @property
    def nbytes(self):return self.mean.nbytes+self.scale.nbytes+self.coeff.nbytes+8

    def __call__(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError("finite first/available source only")
        y=(x-self.mean)/self.scale@self.coeff+self.bias
        return np.maximum(y,0)if self.nonnegative else y


def fit_risk(x,labels,groups,nonnegative=False):
    from .predictive_geometry_uncertainty import group_weights
    x=np.asarray(x,float);y=np.asarray(labels,float);g=np.asarray(groups)
    if x.shape!=(len(y),12)or y.ndim!=1 or g.shape!=y.shape or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError("FIT label shape")
    w=group_weights(g);m=w@x;s=np.maximum(np.sqrt(w@((x-m)**2)),1e-8)
    z=(x-m)/s;b=float(w@y)
    c=np.linalg.solve((z*w[:,None]).T@z+.1*np.eye(12),(z*w[:,None]).T@(y-b))
    return SourceRiskModel(m,s,c,b,nonnegative)


def weighted_quantile(x,w,q):
    x=np.asarray(x,float);w=np.asarray(w,float)
    if x.shape!=w.shape or x.ndim!=1 or not len(x)or not np.isfinite(x).all()or not np.isfinite(w).all()or np.any(w<0)or not w.sum()>0 or not 0<q<1:raise ValueError("weighted quantile")
    i=np.argsort(x,kind='stable')
    return float(x[i[np.searchsorted(np.cumsum(w[i]/w.sum()),q)]])
