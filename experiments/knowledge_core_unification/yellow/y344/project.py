"""Euclidean projection onto joint observed facet mass / simplex polytope."""
import numpy as np
def facet(x):
    z=np.asarray(x,dtype=float)
    if z.shape!=(4,) or not np.isfinite(z).all():raise ValueError('facet')
    a=float(z[0]);b=z[1:];s=np.sort(b)[::-1];theta=-a;chosen=None
    for k in range(1,4):
        t=(float(s[:k].sum())-a)/(k+1)
        if s[k-1]>t and (k==3 or s[k]<=t):chosen=t;break
    if chosen is None:
        if s[0]<=theta:return np.zeros(4)
        raise ValueError('active-set facet')
    p=np.maximum(b-chosen,0.);mass=float(p.sum())
    if mass>1.:
        for k in range(1,4):
            t=(float(s[:k].sum())-1.)/k
            if s[k-1]>t and (k==3 or s[k]<=t):
                p=np.maximum(b-t,0.);mass=float(p.sum());break
    if not 0<=mass<=1.+1e-12:raise ValueError('mass')
    return np.r_[mass,p]
def project(y):
    a=np.asarray(y,dtype=float)
    if a.shape!=(32,) or not np.isfinite(a).all():raise ValueError('field')
    return np.concatenate([facet(z) for z in a.reshape(8,4)])
