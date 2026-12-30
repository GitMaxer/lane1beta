"""Exact finite-sample split-conformal quantile for source candidate scores."""
import math
import numpy as np
from native_flat_scope import require
def nonconformity(scores,mode):
    x=np.asarray(scores,dtype=np.float64);require(x.ndim==2 and len(x)>0 and x.shape[1]>0 and np.isfinite(x).all(),'finite source candidate score matrix')
    if mode=='absolute':return 1-x
    if mode=='relative':return np.max(x,axis=1,keepdims=True)-x
    raise ValueError('unsupported explicit nonconformity')
def threshold(values,alpha):
    x=np.asarray(values,dtype=np.float64);require(x.ndim==1 and len(x)>0 and np.isfinite(x).all()and isinstance(alpha,(float,int))and not isinstance(alpha,bool)and 0<alpha<1,'exact finite calibration values')
    k=math.ceil((len(x)+1)*(1-alpha))
    return (float('inf')if k>len(x)else float(np.partition(x,k-1)[k-1])),k
def fit(scores,y,mode,alpha):
    a=nonconformity(scores,mode);y=np.asarray(y);require(y.shape==(len(a),)and np.issubdtype(y.dtype,np.integer)and np.all((0<=y)&(y<a.shape[1])),'actual source semantic labels')
    return threshold(a[np.arange(len(y)),y],alpha)
def predict(scores,mode,q):
    require(not math.isnan(q),'valid threshold')
    return nonconformity(scores,mode)<=q
def metrics(sets,y=None):
    v=np.asarray(sets,dtype=bool);n=v.sum(axis=1);out=dict(n=len(v),mean_set=float(n.mean()),singleton=int(sum(n==1)),empty=int(sum(n==0)),all_candidates=int(sum(n==v.shape[1])))
    if y is not None:
        y=np.asarray(y);out.update(coverage=int(v[np.arange(len(v)),y].sum()),singleton_correct=int(sum((n==1)&v[np.arange(len(v)),y])))
    return out
