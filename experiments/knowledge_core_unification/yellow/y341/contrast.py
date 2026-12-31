"""Finite nonnegative source-neutral mass-preserving contrast shaping."""
import numpy as np
def enhance(b):
    a=np.asarray(b,dtype=np.float32)
    if a.shape!=(128,) or not np.isfinite(a).all() or np.any(a<0):raise ValueError('actual nonnegative basal conductance')
    v=a.astype(np.float64);mass=float(v.sum())
    if mass==0:return a.copy()
    m=mass/len(v);h=np.maximum(0.,m+4*(v-m));out=(h*(mass/float(h.sum()))).astype(np.float32)
    if abs(float(out.astype(float).sum())-mass)>1e-6*max(1.,mass) or float(out.max())>4*float(a.max())+1e-6:raise ValueError('conductance conservation')
    return out
