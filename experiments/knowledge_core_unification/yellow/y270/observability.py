"""Model-independent physical ambiguity bounds. No fitting or held tuning."""
from __future__ import annotations
import numpy as np


def bounds(x,y,constants=(0.,1.,2.,4.,8.,16.)):
    """MSE lower bound for deterministic L-Lipschitz predictors.

    For disjoint pairs, triangle inequality gives e_i+e_j >=
    ||y_i-y_j||-L||x_i-x_j||. Sum of squared errors >= half
    the squared positive excess. Greedy disjoint pairing is a safe,
    not necessarily sharp, bound. Exact collision SSE uses all groups.
    """
    x=np.array(x,dtype=float,order="C",copy=True);y=np.asarray(y,dtype=float)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(x)<2 or not x.shape[1] or not y.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('finite paired matrices')
    # Signed-zero must not split an exactly identical observation.
    x[x==0]=0
    groups={}
    for i,v in enumerate(x):groups.setdefault(v.tobytes(),[]).append(i)
    sse=float(sum(np.sum((y[ids]-y[ids].mean(axis=0))**2) for ids in groups.values()))
    denom=y.size
    pairs=[]
    for i in range(len(x)):
        for j in range(i):
            dx=float(np.linalg.norm(x[i]-x[j]));dy=float(np.linalg.norm(y[i]-y[j]))
            pairs.append((i,j,dx,dy))
    curves=[]
    for L in constants:
        if not np.isfinite(L) or L<0:raise ValueError('nonnegative finite Lipschitz constant')
        weights=sorted(((max(0.,dy-L*dx)**2/2,i,j) for i,j,dx,dy in pairs),reverse=True)
        used=set();matching=[]
        for w,i,j in weights:
            if w<=0:break
            if i not in used and j not in used:used.update((i,j));matching.append((i,j,w))
        cost=sum(w for _,_,w in matching)
        curves.append(dict(L=float(L),mse_lower_bound=max(sse,cost)/denom,pairs=len(matching)))
    return dict(n=len(x),unique=len(groups),exact_collision_mse_lower_bound=sse/denom,
                exact_colliding_sources=sum(len(v) for v in groups.values() if len(v)>1),
                exact_conflicting_pairs=sum(dx==0 and dy>0 for _,_,dx,dy in pairs),
                lower_bounds=curves)
