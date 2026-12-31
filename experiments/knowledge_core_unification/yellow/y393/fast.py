"""Exact top-cardinality special case before guarded reference MILP."""
import numpy as np
from ..y391.guard import choose,GUARD,Q,BASE,CAP
from ..y388.optimal import solve
def fast(gap,slope,eligible,priority,target,*,limit=.10):
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);p=np.asarray(priority,dtype=float)
    if g.shape!=(128,) or k.shape!=g.shape or e.shape!=g.shape or p.shape!=g.shape or e.dtype!=bool or not np.isfinite(g).all() or not np.isfinite(k).all() or np.any(k<=0) or not np.isfinite(p).all() or type(target) is not int or target<0 or target>e.sum():
        return (*choose(gap,slope,eligible,priority,target,limit=limit),False)
    C=int(CAP*Q)
    on=(BASE+(GUARD+1e-10-g)/k)*Q;off=(BASE+(-GUARD-1e-10-g)/k)*Q
    if not np.isfinite(on).all() or not np.isfinite(off).all():return (*choose(g,k,e,p,target,limit=limit),False)
    can_on=e&(on<C);can_off=(~e)|(off>=0)
    if np.any(~(can_on|can_off)):return (*choose(g,k,e,p,target,limit=limit),False)
    fixed=~can_off;s=fixed.copy();free=np.flatnonzero(can_on&can_off);n=target-int(fixed.sum())
    if not 0<=n<=len(free):return (*choose(g,k,e,p,target,limit=limit),False)
    order=free[np.lexsort((free,-p[free]))];s[order[:n]]=True
    q=solve(g+np.where(s,-GUARD,GUARD),k,e,s)
    if q is None:return (*choose(g,k,e,p,target,limit=limit),False)
    v,cert=q;actual=g+k*(v-BASE)
    if np.any(actual[e&s]<=GUARD) or np.any(actual[e&~s]>-GUARD) or not np.array_equal(e&(actual>0),s):return (*choose(g,k,e,p,target,limit=limit),False)
    return (v,s,cert),'optimal',True
