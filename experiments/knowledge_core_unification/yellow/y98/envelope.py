"""Exact endpoint pruning for the detached Y97 debt interpolation.

For row i and rival r, violation is an affine function of segment t.
A rival nonpositive at both endpoints cannot contribute on t in [0,1].
Numerical tolerance is conservative and no top-k approximation is used.
"""
import numpy as np
from slab import margins

def compile_debt(x,z,Q,S,y,e,g,f):
    x,z,Q,S,e,f=map(lambda a:np.asarray(a,np.float64),(x,z,Q,S,e,f))
    y=np.asarray(y,dtype=np.int64)
    if (x.ndim!=1 or z.shape!=x.shape or Q.shape!=(len(y),len(x))
        or S.shape!=(len(y),len(e)) or f.shape!=y.shape
        or not all(np.isfinite(a).all() for a in (x,z,Q,S,e,f))
        or not np.isfinite(g) or g<=0 or np.any(y<0) or np.any(y>=len(e))
        or np.linalg.norm(z)>np.linalg.norm(x)+1e-8):
        raise ValueError("fixed finite native directions")
    pos=margins(S,y)>0
    q0=Q@z;q1=Q@x;rows=[];total=eligible=0
    for i in np.flatnonzero(pos):
        t=y[i];c=g*(e-e[t]);raw=f[i]+S[i]-S[i,t]
        a=raw+c*q0[i];b=raw+c*q1[i]
        # Include borderline endpoint lines as well; only strict negative
        # beyond roundoff on both endpoints can be removed.
        pad=1e-12*max(1.,float(np.max(np.abs(S[i]))),float(np.max(np.abs(c)))*max(abs(q0[i]),abs(q1[i])))
        keep=(a>=-pad)|(b>=-pad);keep[t]=False
        rows.append((a[keep].copy(),(b-a)[keep].copy()))
        total+=len(e)-1;eligible+=int(keep.sum())
    def evaluate(t):
        if not np.isfinite(t) or not 0<=t<=1:raise ValueError("segment only")
        return float(sum(max(0.,float(np.max(a+t*b))) for a,b in rows if len(a)))
    return evaluate,dict(rival_lines=total,retained_lines=eligible,positive_rows=int(pos.sum()),execution_permitted=False)

def interpolate(x,z,Q,S,y,e,g,f,fraction):
    if not 0<=fraction<=1:raise ValueError("fixed budget")
    debt,meta=compile_debt(x,z,Q,S,y,e,g,f)
    d0=debt(0.);d1=debt(1.)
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
    q=(1.-t)*np.asarray(z)+t*np.asarray(x)
    val=debt(t)
    assert val<=limit+1e-8 and np.linalg.norm(q)<=np.linalg.norm(x)+1e-8
    return q,dict(native_fraction=t,baseline_debt=d0,native_debt=d1,budget=limit,actual_debt=val,**meta)
