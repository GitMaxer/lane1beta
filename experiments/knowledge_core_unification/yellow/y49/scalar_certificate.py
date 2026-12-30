"""Exact frozen-source scalar gain feasibility, not native update execution."""
import numpy as np
from selection import margins,require
def cap(S,y,D,mode="floor",tau=.05):
    S=np.asarray(S,np.float64);D=np.asarray(D,np.float64);y=np.asarray(y,dtype=int)
    require(S.ndim==2 and D.shape==S.shape and len(y)==len(S)>0 and S.shape[1]>1 and np.isfinite(S).all()and np.isfinite(D).all()and np.all((0<=y)&(y<S.shape[1])),"bounded actual local score geometry")
    m=margins(S,y);positive=m>0
    if mode=="floor":floor=np.minimum(m,tau)
    elif mode=="fraction":floor=.8*m
    elif mode=="no_cross":floor=np.zeros_like(m)
    else:raise ValueError("mode")
    bound=1.;who=None
    for i in np.flatnonzero(positive):
        for j in range(S.shape[1]):
            if j==y[i]:continue
            base=S[i,y[i]]-S[i,j];slope=D[i,y[i]]-D[i,j]
            if slope<0:
                v=max(0.,float((base-floor[i])/(-slope)))
                if v<bound:bound=v;who=(int(i),int(j))
    # Feasible closed interval, conservative nextafter toward zero for rounding.
    alpha=float(np.nextafter(bound,0.)) if 0.<bound<1 else float(bound)
    v=margins(S+alpha*D,y)
    require(np.max(np.maximum(floor[positive]-v[positive],0.))<1e-10 if positive.any()else True,"exact scaled frozen reserve")
    return dict(cap=alpha,binding=who,positive=int(positive.sum()),mode=mode,feasible_quarter=alpha>=.25,feasible_half=alpha>=.5,execution_permitted=False)
