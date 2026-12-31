"""Exact integer minimum-L2 allocation on a box with deterministic ties."""
import numpy as np
def min_squared(lo,hi,budget):
    l=np.asarray(lo);h=np.asarray(hi)
    if l.ndim!=1 or h.shape!=l.shape or not len(l) or l.dtype.kind not in 'iu' or h.dtype.kind not in 'iu' or np.any(l<0) or np.any(l>h) or type(budget) is not int:
        raise ValueError('integer feasible box')
    # Bounded physical coordinates; Python integer sums prevent overflow.
    if max(map(int,h))>2**31-1 or len(l)>65536:raise ValueError('bounded integer box')
    l=l.astype(np.int64);h=h.astype(np.int64)
    if not int(l.sum())<=budget<=int(h.sum()):raise ValueError('infeasible budget')
    left=int(l.min());right=int(h.max())+1
    while left+1<right:
        m=(left+right)//2
        if int(np.clip(m,l,h).sum())<=budget:left=m
        else:right=m
    x=np.clip(left,l,h);r=budget-int(x.sum())
    candidates=np.flatnonzero((l<=left)&(left<h))
    if r<0 or r>len(candidates):raise AssertionError('water level remainder')
    x[candidates[:r]]+=1
    assert int(x.sum())==budget and np.all(x>=l) and np.all(x<=h)
    return x
def solve(gap,slope,eligible,desired,*,base=1.5,cap=6.):
    """Same conservative discrete sign intervals as Y385, optimal squared current shift."""
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);s=np.asarray(desired)
    Q=256
    if g.shape!=(128,) or k.shape!=g.shape or e.shape!=g.shape or s.shape!=g.shape or e.dtype!=bool or s.dtype!=bool or not np.isfinite(g).all() or not np.isfinite(k).all() or np.any(k<=0) or not np.isfinite(base) or not np.isfinite(cap) or base<0 or cap<base or int(base*Q)!=base*Q or int(cap*Q)!=cap*Q:raise ValueError('typed finite physical state')
    if np.any(s&~e):return None
    n=int(cap*Q);total=int(base*128*Q);lo=np.zeros(128,dtype=np.int64);hi=np.full(128,n,dtype=np.int64)
    on=e&s;off=e&~s;cut_on=(base+(1e-10-g)/k)*Q;cut_off=(base+(-1e-10-g)/k)*Q
    if not np.isfinite(cut_on).all() or not np.isfinite(cut_off).all():raise ValueError('overflow')
    if np.any(cut_on[on]>=n) or np.any(cut_off[off]<0):return None
    lo[on]=np.floor(np.clip(cut_on[on],-1,n)).astype(np.int64)+1;hi[off]=np.floor(np.clip(cut_off[off],-1,n)).astype(np.int64)
    if np.any(lo>hi) or int(lo.sum())>total or int(hi.sum())<total:return None
    x=min_squared(lo,hi,total);v=x.astype(float)/Q
    if not np.array_equal(e&(g+k*(v-base)>0),s):raise AssertionError('certificate failed')
    # Exchange proof: all feasible unit additions have marginal squared cost
    # >= all feasible unit removals, so no improving exchange exists.
    add=x<hi;remove=x>lo;violation=bool(add.any() and remove.any() and (2*x[add]+1).min()<(2*x[remove]-1).max())
    if violation:raise AssertionError('integer optimum exchange certificate')
    return v,dict(min_current_units=int(lo.sum()),max_current_units=int(hi.sum()),budget_units=total,optimal=True)
