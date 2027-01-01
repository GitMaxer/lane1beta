"""Maximal segment toward native while all current positive read margins survive."""
import numpy as np
from slab import margins
def choose(x,z,Q,S,y,e,g,floor):
    x,z,Q,S,e=map(lambda a:np.asarray(a,np.float64),(x,z,Q,S,e))
    y=np.asarray(y,dtype=np.int64)
    if (x.ndim!=1 or z.shape!=x.shape or Q.shape!=(len(y),len(x))
        or S.shape!=(len(y),len(e)) or not all(np.isfinite(a).all() for a in (x,z,Q,S,e))
        or not np.isfinite(g) or g<=0 or not 1e-4<=floor<=.05
        or np.any(y<0) or np.any(y>=len(e)) or np.linalg.norm(z)>np.linalg.norm(x)+1e-8):
        raise ValueError("fixed finite native source directions")
    base=margins(S,y);positive=base>0.;f=np.clip(base,0.,floor)
    q0=Q@z;q1=Q@x;alpha=1.;active=0
    for i in np.flatnonzero(positive):
        t=y[i];c=g*(e[t]-e);m0=S[i,t]-S[i]+c*q0[i];s=c*(q1[i]-q0[i])
        m0[t]=np.inf
        if np.min(m0)<f[i]-1e-8:raise ValueError("base endpoint violates survival")
        neg=s<0
        if neg.any():
            bound=float(np.min(np.maximum(m0[neg]-f[i],0.)/(-s[neg])))
            if bound<alpha:alpha=bound;active+=1
    # Stay a tiny distance inside a binding segment; actual FP32
    # rounding remains independently measured in forecast.
    alpha=max(0.,min(1.,alpha));a=alpha if alpha==1. else max(0.,alpha-1e-8)
    q=(1.-a)*z+a*x
    m=margins(S+g*np.outer(Q@q,e),y)
    assert np.all(m[positive]>=f[positive]-1e-8) and np.linalg.norm(q)<=np.linalg.norm(x)+1e-8
    return q,dict(floor=floor,native_fraction=a,active_bound_changes=active,eligible=int(positive.sum()),execution_permitted=False)
