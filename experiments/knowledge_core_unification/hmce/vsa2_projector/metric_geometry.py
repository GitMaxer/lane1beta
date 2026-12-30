"""Numerical metric kernels and geometry diagnostics, independent of codec width.

Squared Euclidean distance preserves nearest-neighbor order, but is not itself
a metric (triangle inequality may fail). Never substitute L1/Linf for fitted
ellipsoid support. They are separately reported movement-cost models.
"""
from __future__ import annotations

import math
import numpy as np


def _matrix(x):
    a=np.asarray(x,dtype=np.float64)
    if (a.ndim!=2 or not 1<=a.shape[0]<=2048 or not 1<=a.shape[1]<=512
            or not np.isfinite(a).all() or np.max(np.abs(a))>1e9):
        raise ValueError("bounded finite observation matrix (N<=2048,D<=512)")
    return a


def pairwise_sq(a,b=None,*,block=128):
    """Blocked Gram distance, direct recomputation near cancellation.

    Translation by a common origin reduces cancellation for large common
    offsets. A conservative roundoff envelope triggers direct differences;
    do not simply clip all negative/near-zero Gram distances to zero.
    O(N*M*D) arithmetic, O(N*M) output, bounded temporary memory.
    """
    a=_matrix(a);same=b is None;b=a if same else _matrix(b)
    if a.shape[1]!=b.shape[1] or type(block) is not int or not 16<=block<=256:
        raise ValueError("matched dimensions and bounded block")
    origin=a[0];x=a-origin;y=x if same else b-origin
    xn=np.einsum("ij,ij->i",x,x);yn=xn if same else np.einsum("ij,ij->i",y,y)
    out=np.empty((len(x),len(y)),dtype=float)
    eps=128*np.finfo(float).eps*a.shape[1]
    for start in range(0,len(x),block):
        stop=min(start+block,len(x))
        upper=xn[start:stop,None]+yn[None,:]
        d=upper-2*(x[start:stop]@y.T)
        near=d<=eps*np.maximum(upper,1e-300)
        if same:
            ii=np.arange(stop-start);jj=np.arange(start,stop)
            d[ii,jj]=0.;near[ii,jj]=False
        # The direct-difference temporary is bounded even when all pairs
        # are duplicates or nearly coincident.
        ii,jj=np.nonzero(near)
        for k in range(0,len(ii),1024):
            i=ii[k:k+1024];j=jj[k:k+1024]
            delta=a[start+i]-b[j]
            d[i,j]=np.einsum("ij,ij->i",delta,delta)
        out[start:stop]=d
    if np.any(out<0) or not np.isfinite(out).all():
        raise ArithmeticError("invalid distance matrix")
    return out


def screening_sq(delta,limits):
    """Same compare as norm(delta)>limits, sqrt only near the boundary."""
    delta=np.asarray(delta,dtype=float);limits=np.asarray(limits,dtype=float)
    if delta.ndim!=2 or limits.shape!=(len(delta),) or np.any(limits<0):
        raise ValueError("matched nonnegative screening radii")
    d2=np.einsum("ij,ij->i",delta,delta);r2=limits*limits
    reject=d2>r2
    # Match the previous norm comparison for numerically borderline points.
    near=np.abs(d2-r2)<=64*np.finfo(float).eps*np.maximum(d2,r2)
    for i in np.flatnonzero(near):
        reject[i]=np.linalg.norm(delta[i])>limits[i]
    return reject


def movement_cost(a,b,*,speed=None):
    """L1 sequential and Linf simultaneous axis travel; explicit units.

    If speed is supplied, each absolute displacement is normalized by its
    positive per-axis speed, yielding modeled travel times. L2 and L2² are
    displacement measures (or in normalized units), not physical energy.
    """
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if (a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all()
            or not np.isfinite(b).all()):
        raise ValueError("matched finite coordinate vectors")
    d=np.abs(a-b)
    if speed is not None:
        speed=np.asarray(speed,dtype=float)
        if speed.shape!=d.shape or not np.isfinite(speed).all() or np.any(speed<=0):
            raise ValueError("positive per-axis speed")
        d=d/speed
    sq=float(d@d)
    if not math.isfinite(sq):
        raise ValueError("unbounded movement cost")
    return {"l2_sq":sq,"l2":math.sqrt(sq),"l1":float(d.sum()),"linf":float(d.max())}


def dimension_report(fit,held,*,energy=.95):
    """Fit-only linear rank proxy and held reconstruction, not topology dimension."""
    f,h=_matrix(fit),_matrix(held)
    if f.shape[1]!=h.shape[1] or len(f)<2 or not 0<energy<=1:
        raise ValueError("matched disjoint fit/held observations")
    mu=f.mean(0);x=f-mu
    _,s,v=np.linalg.svd(x,full_matrices=False)
    e=s*s;total=float(e.sum());tol=max(x.shape)*np.finfo(float).eps*s[0]
    rank=int(np.sum(s>tol))
    k=0 if total<=0 else min(rank,int(np.searchsorted(np.cumsum(e),total*energy,side="left")+1))
    participation=float(total*total/(e@e)) if total>0 else 0.
    z=h-mu;projection=(z@v[:k].T)@v[:k]
    err=float(np.sum((z-projection)**2));norm=float(np.sum(z*z))
    return {"ambient_width":f.shape[1],"fit_n":len(f),"held_n":len(h),
            "fit_numeric_rank":rank,"fit_energy_rank":k,"energy_fraction":energy,
            "participation_ratio":participation,"held_relative_squared_residual":err/norm if norm else 0.,
            "held_rmse":math.sqrt(err/max(1,z.size)),"scope":"linear geometry diagnostic only"}
