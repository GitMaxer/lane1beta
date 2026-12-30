"""Empirical drift ball diagnostic, NOT authority or formal radius guarantee."""
import numpy as np
def bounds(W,x,t,r):
 W=np.asarray(W,np.float32);x=np.asarray(x,np.float64)
 if W.ndim!=2 or x.shape!=(W.shape[0],)or not np.isfinite(x).all()or not np.isfinite(W).all()or not np.isfinite(r)or r<0 or not 0<=t<W.shape[1]:raise ValueError("finite explicit radius and feature")
 wt=W[:,t].astype(np.float64);lb=np.inf;ub=np.inf
 for lo in range(0,W.shape[1],2048):
  hi=min(lo+2048,W.shape[1]);D=wt[:,None]-W[:,lo:hi].astype(np.float64);d=x@D;n=np.linalg.norm(D,axis=0);l=d-r*n;u=d+r*n
  if lo<=t<hi:l[t-lo]=np.inf;u[t-lo]=np.inf
  lb=min(lb,float(l.min()));ub=min(ub,float(u.min()))
 return lb,ub
