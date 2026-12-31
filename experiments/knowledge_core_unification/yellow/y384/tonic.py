"""Finite nonnegative simplex allocation of existing tonic current only."""
import numpy as np
Q=256
BASE=1.5
CAP=6.
def allocate(basal):
    x=np.asarray(basal,dtype=np.float64)
    if x.shape!=(128,) or np.any(x<0) or not np.isfinite(x).all() or np.any(x>np.finfo('<f4').max):raise ValueError('finite nonnegative 128-cell native basal')
    z=x-x.mean();std=float(np.sqrt(np.mean(z*z)))
    if std<=1e-12:return np.full(128,BASE,dtype='<f4')
    v=BASE+2.*z/std
    lo=float(v.min()-CAP);hi=float(v.max())
    for _ in range(64):
        mid=(lo+hi)/2
        if np.clip(v-mid,0,CAP).sum()>128*BASE:lo=mid
        else:hi=mid
    y=np.clip(v-(lo+hi)/2,0,CAP)*Q
    n=np.floor(y).astype(np.int64);remaining=int(128*BASE*Q)-int(n.sum())
    if not 0<=remaining<=128:raise ValueError('finite simplex remainder')
    order=np.lexsort((np.arange(128),-(y-n)))
    for i in order:
        if remaining==0:break
        if n[i]<int(CAP*Q):n[i]+=1;remaining-=1
    if remaining or n.sum()!=128*BASE*Q or np.any(n<0) or np.any(n>CAP*Q):raise ValueError('exact allocation')
    return (n/Q).astype('<f4')
def rotate(x,zone):
    if type(zone) is not int or zone not in (0,1):raise ValueError('zone')
    v=np.asarray(x,dtype=float)
    if (v.shape!=(128,) or not np.isfinite(v).all() or np.any(v<0) or np.any(v>CAP) or
            not np.array_equal(v*Q,np.rint(v*Q)) or float(v.sum())!=128*BASE):raise ValueError('exact bounded current')
    a=v.astype('<f4')
    return np.roll(a,47+14*zone)
