"""Independent, local event-conditioned mutable rectangular knowledge operator."""
import numpy as np

def unit_feature(x):
    a=np.asarray(x,dtype=np.float64).reshape(-1)
    if a.shape!=(128,) or not np.isfinite(a).all():raise ValueError('physical feature')
    n=float(np.linalg.norm(a))
    return None if n<=1e-12 else a/n

def old_span(rows):
    if not len(rows):return np.empty((128,0),dtype=np.float64)
    a=np.asarray(rows,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=128 or not np.isfinite(a).all():raise ValueError('old observed feature span')
    _,s,Vh=np.linalg.svd(a,full_matrices=False)
    return Vh[s>1e-10].T.copy()

def proposal(M,x,y,Q=None):
    M=np.asarray(M,dtype=np.float64);x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if M.ndim!=2 or M.shape[0]!=128 or x.shape!=(128,) or y.shape!=(M.shape[1],) or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(M).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('local operator inputs')
    error=y-x@M
    u=x if Q is None else x-Q@(Q.T@x)
    n=float(np.linalg.norm(u))
    if n<=1e-8:return M.copy(),dict(applied=False,orthogonal_norm=n,delta_norm=0.,old_coordinates_max=0.)
    direction=u/n
    delta=np.outer(direction,error);after=M+delta
    oldmax=float(np.max(abs(Q.T@delta))) if Q is not None and Q.size else 0.
    if oldmax>1e-9:raise ValueError('old span drift')
    return after,dict(applied=True,orthogonal_norm=n,delta_norm=float(np.linalg.norm(delta)),old_coordinates_max=oldmax)

def read(M,x):
    return np.asarray(x,dtype=np.float64)@np.asarray(M,dtype=np.float64)
