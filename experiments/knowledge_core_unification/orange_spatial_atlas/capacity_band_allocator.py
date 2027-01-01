"""Finite equal-budget band allocation with explicit no-starvation floor.
CAL capacity curve is numerical confidence evidence, not source truth.
"""
import numpy as np
from itertools import product
from .adaptive_atlas_bands import allocate

def floor_allocate(counts,bands):
    c=np.asarray(counts,int);a=np.zeros(len(c),int)
    if np.count_nonzero(c)>bands:return allocate(c,bands,adaptive=True)
    a[c>0]=1
    for _ in range(bands-int(a.sum())):a[np.argmax(c/(a+1))]+=1
    return tuple(map(int,a))

def monotonic_curve(curve):
    a=np.asarray(curve,float)
    if a.ndim!=2 or a.shape[0]<2 or a.shape[1]<2 or not np.isfinite(a).all()or np.any((a<0)|(a>1)):raise ValueError("finite load×band CAL curve")
    return np.maximum.accumulate(np.minimum.accumulate(a,axis=0),axis=1)

def utility_allocate(counts,bands,loads,curve):
    c=np.asarray(counts,int);l=np.asarray(loads,int);a=monotonic_curve(curve)
    if len(c)not in (2,4)or np.any(c<0)or not c.sum()or type(bands)is not int or not 1<=bands<=8 or a.shape!=(len(l),bands+1)or np.any(np.diff(l)<=0):raise ValueError("bounded allocation inputs")
    p=np.stack([np.interp(c,l,a[:,k])for k in range(bands+1)],axis=1)
    occupied=np.count_nonzero(c)
    # Exact small integer allocation; expected per-query fidelity under CAL,
    # explicit occupied minimum when possible, no HELD object information.
    opts=[]
    for q in product(range(bands+1),repeat=len(c)-1):
        last=bands-sum(q)
        if last<0:continue
        v=(*q,last)
        if occupied<=bands and any(x>0 and y==0 for x,y in zip(c,v)):continue
        score=float(np.sum(c*p[np.arange(len(c)),v]))
        # On utility ties prefer deterministic floor-balancing.
        bal=float(np.sum(c*c/(1+np.asarray(v))))
        opts.append((score,-bal,v))
    return max(opts)[2]
