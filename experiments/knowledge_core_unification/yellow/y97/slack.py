"""Research-only continuous tradeoff in local native rank-one update.

No held labels, live writes, source authority, or inference intervention.
"""
import numpy as np
from slab import margins

def interpolate(x,z,Q,S,y,e,g,f, fraction):
    x,z,Q,S,e,f=map(lambda a:np.asarray(a,np.float64),(x,z,Q,S,e,f))
    y=np.asarray(y,dtype=np.int64)
    if (x.ndim!=1 or z.shape!=x.shape or Q.shape!=(len(y),len(x))
        or S.shape!=(len(y),len(e)) or f.shape!=y.shape
        or not all(np.isfinite(a).all() for a in (x,z,Q,S,e,f))
        or not np.isfinite(g) or g<=0 or not 0<=fraction<=1
        or np.any(y<0) or np.any(y>=len(e)) or np.linalg.norm(z)>np.linalg.norm(x)+1e-8):
        raise ValueError("fixed finite origin-feasible native directions")
    pos=margins(S,y)>0
    q0=Q@z; q1=Q@x
    # Positive-floor debt is the sum of hinge loss of all-rival margins.
    # Each margin is a minimum of affine functions of the interpolation
    # coefficient; debt is convex, hence monotone from its zero endpoint.
    def debt(t):
        m=margins(S+g*np.outer(q0+t*(q1-q0),e),y)
        return float(np.maximum(f[pos]-m[pos],0.).sum())
    d0=debt(0.); d1=debt(1.)
    if d0>1e-8:raise ValueError("protected endpoint is infeasible")
    limit=d0+fraction*max(0.,d1-d0)
    if d1<=limit+1e-12:t=1.
    elif fraction==0:t=0.
    else:
        lo,hi=0.,1.
        for _ in range(24):
            mid=(lo+hi)/2
            if debt(mid)<=limit:lo=mid
            else:hi=mid
        t=lo
    q=(1.-t)*z+t*x
    val=debt(t)
    assert val<=limit+1e-8 and np.linalg.norm(q)<=np.linalg.norm(x)+1e-8
    return q,dict(native_fraction=t,baseline_debt=d0,native_debt=d1,budget=limit,actual_debt=val,execution_permitted=False)
