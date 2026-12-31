"""Actual current-provenance feature; no new native event or source identity tag."""
import numpy as np
from ..y323.operator import unit_feature

def feature(raw,source,mode):
    a=np.asarray(raw,dtype=np.float64).reshape(-1);s=np.asarray(source).reshape(-1)
    if a.shape!=(128,) or s.shape!=(128,) or not np.isfinite(a).all() or not np.isin(s,(-2,-1,0,1)).all() or not np.array_equal(a==0,s==-1):raise ValueError('invalid observed Mesh')
    n=int(np.sum(s>=0))
    if n==0:return None
    if mode=='raw':z=a
    elif mode=='current':z=np.where(s>=0,a,0.)
    elif mode=='magnitude':
        order=np.lexsort((np.arange(128),-abs(a)))[:n];z=np.zeros_like(a);z[order]=a[order]
    else:raise ValueError('unknown feature mode')
    return unit_feature(z)
