"""Event-qualified physical compartment feature and dimensionality-neutral local M."""
import numpy as np

def feature(z,mode):
    a=np.asarray(z,dtype=np.float64)
    if a.shape!=(2,128) or not np.isfinite(a).all():raise ValueError('invalid observed compartment')
    if mode=='centered':a=a-a.mean(axis=1,keepdims=True)
    elif mode!='raw':raise ValueError('mode')
    x=a.reshape(-1);n=float(np.linalg.norm(x))
    return None if n<=1e-12 else x/n

def old_span(rows,width):
    if not len(rows):return np.empty((width,0),dtype=np.float64)
    a=np.asarray(rows,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=width or not np.isfinite(a).all():raise ValueError('old observed feature span')
    _,s,Vh=np.linalg.svd(a,full_matrices=False)
    return Vh[s>1e-10].T.copy()

def proposal(M,x,y,Q=None):
    M=np.asarray(M,dtype=np.float64);x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if M.ndim!=2 or x.shape!=(M.shape[0],) or y.shape!=(M.shape[1],) or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(M).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('local operator inputs')
    error=y-x@M;u=x if Q is None else x-Q@(Q.T@x);n=float(np.linalg.norm(u))
    if n<=1e-8:return M.copy(),False
    delta=np.outer(u/n,error);after=M+delta
    if Q is not None and Q.size and float(np.max(abs(Q.T@delta)))>1e-9:raise ValueError('old span drift')
    return after,True
