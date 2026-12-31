"""Constrained online secant update with norm cap; only actual past features form Q."""
import numpy as np
from ..y332.geometry import old_span

def step(M,x,y,Q,cap):
    if cap not in (1,2):raise ValueError('fixed cap')
    M=np.asarray(M,dtype=np.float64);x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if M.ndim!=2 or x.shape!=(M.shape[0],) or y.shape!=(M.shape[1],) or not np.isfinite(M).all() or not np.isfinite(x).all() or not np.isfinite(y).all() or abs(float(np.linalg.norm(x))-1)>1e-10:raise ValueError('operator')
    u=x if Q is None else x-Q@(Q.T@x);n=float(np.linalg.norm(u));e=y-x@M
    if n<=1e-8:return M.copy(),dict(applied=False,drift=0.,ratio=0.,n=n)
    delta=np.outer(u/n,e)*min(cap,1/n)
    drift=float(np.max(abs(Q.T@delta))) if Q is not None and Q.size else 0.
    if drift>1e-9:raise ValueError('protected drift')
    ratio=float(np.linalg.norm(delta))/max(float(np.linalg.norm(e)),1e-30)
    assert ratio<=cap+1e-10
    return M+delta,dict(applied=True,drift=drift,ratio=ratio,n=n)
