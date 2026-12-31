"""Finite discrete fixed-current comparator feasibility (frozen state only)."""
import numpy as np
Q=256
def fence(gap,slope,eligible,desired,*,base=1.5,cap=6.):
    """Exact integer lower/upper allocations for desired comparator bitset.
    A small conservative outward gate treats rounding-sensitive boundaries as unsupported.
    No extra budget or permission to write native state.
    """
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);s=np.asarray(desired)
    if g.shape!=(128,) or k.shape!=g.shape or e.shape!=g.shape or s.shape!=g.shape or e.dtype!=bool or s.dtype!=bool or not np.isfinite(g).all() or not np.isfinite(k).all() or np.any(k<=0) or not np.isfinite(base) or not np.isfinite(cap) or base<0 or cap<base or int(base*Q)!=base*Q or int(cap*Q)!=cap*Q:raise ValueError('typed finite physical state')
    if np.any(s&~e):return None
    n=int(cap*Q);total=int(base*128*Q);lo=np.zeros(128,dtype=np.int64);hi=np.full(128,n,dtype=np.int64)
    # Strict ON; require margin >1e-10, safe OFF <=-1e-10, so near
    # zero is intentionally not certified by this numerical implementation.
    cut_on=(base+(1e-10-g)/k)*Q;cut_off=(base+(-1e-10-g)/k)*Q
    if np.any(~np.isfinite(cut_on)) or np.any(~np.isfinite(cut_off)):raise ValueError('overflow')
    on=e&s;off=e&~s
    if np.any(cut_on[on]>=n) or np.any(cut_off[off]<0):return None
    lo[on]=np.floor(np.clip(cut_on[on],-1,n)).astype(np.int64)+1
    hi[off]=np.floor(np.clip(cut_off[off],-1,n)).astype(np.int64)
    if np.any(lo>hi) or int(lo.sum())>total or int(hi.sum())<total:return None
    # Any integer vector in box with total is feasible; choose closest
    # to uniform by integer water-fill, deterministic tie break.
    x=np.clip(np.full(128,int(base*Q)),lo,hi);diff=total-int(x.sum())
    while diff:
        idx=np.flatnonzero(x<hi) if diff>0 else np.flatnonzero(x>lo)
        if not len(idx):raise AssertionError('feasible box, no slack')
        step=max(1,abs(diff)//len(idx))
        if diff>0:
            delta=np.minimum(hi[idx]-x[idx],step);delta=np.minimum(delta,np.maximum(0,diff-np.r_[0,np.cumsum(delta)[:-1]]));x[idx]+=delta;diff-=int(delta.sum())
        else:
            delta=np.minimum(x[idx]-lo[idx],step);delta=np.minimum(delta,np.maximum(0,-diff-np.r_[0,np.cumsum(delta)[:-1]]));x[idx]-=delta;diff+=int(delta.sum())
    out=x.astype(float)/Q;v=g+k*(out-base)
    if not np.array_equal((v>0)&e,s) or x.sum()!=total or np.any(x<lo)|np.any(x>hi):raise AssertionError('certificate failed')
    return out,dict(min_current_units=int(lo.sum()),max_current_units=int(hi.sum()),budget_units=total,margin_min=float(np.min(abs(v[e]))) if e.any() else None)
def possible(gap,eligible,*,base=1.5,cap=6.,slope_upper=1.):
    """Necessary reachability using only upper bound on unknown actual slope."""
    g=np.asarray(gap,dtype=float);e=np.asarray(eligible)
    if g.shape!=(128,) or e.shape!=g.shape or e.dtype!=bool or not np.isfinite(g).all() or base<0 or cap<base or slope_upper<=0:raise ValueError('invalid bound')
    return e&(g+(cap-base)*slope_upper>0),e&(g-base*slope_upper<=0)
