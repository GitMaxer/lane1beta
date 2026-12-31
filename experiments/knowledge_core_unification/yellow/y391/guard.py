"""Guarded reference count optimizer for a local prospective diagnostic."""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from ..y388.optimal import solve
Q=256;BASE=1.5;CAP=6.;GUARD=2e-4
def choose(gap,slope,eligible,priority,target,*,limit=.10):
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);p=np.asarray(priority,dtype=float)
    if g.shape!=(128,) or k.shape!=g.shape or e.shape!=g.shape or p.shape!=g.shape or e.dtype!=bool or not np.isfinite(g).all() or not np.isfinite(k).all() or np.any(k<=0) or not np.isfinite(p).all() or type(target) is not int or target<0 or target>e.sum():return None,'invalid_target'
    C=int(CAP*Q);B=int(BASE*128*Q)
    on=(BASE+(GUARD+1e-10-g)/k)*Q;off=(BASE+(-GUARD-1e-10-g)/k)*Q
    if not np.isfinite(on).all() or not np.isfinite(off).all():return None,'nonfinite'
    lower=np.zeros(128,np.int64);upper=np.full(128,C,np.int64)
    lower[e]=np.floor(np.clip(on[e],-1,C)).astype(np.int64)+1;upper[e]=np.floor(np.clip(off[e],-1,C)).astype(np.int64)
    can_on=e&(on<C);can_off=(~e)|(off>=0)
    if np.any(~(can_on|can_off)):return None,'no_cell_mask'
    lo=(~can_off).astype(float);hi=can_on.astype(float)
    if int(lo.sum())>target or int(hi.sum())<target:return None,'count_bound'
    # Invalid OFF cells are fixed ON so upper contribution cancels exactly.
    benefit=C-upper
    mat=np.stack((np.ones(128),lower,benefit)).astype(float)
    L=np.array([target,-np.inf,B-int(upper.sum())]);U=np.array([target,B,np.inf])
    scale=max(1.,float(np.max(abs(p))))
    r=milp(-p/scale,integrality=np.ones(128),bounds=Bounds(lo,hi),constraints=LinearConstraint(mat,L,U),options={'time_limit':limit,'mip_rel_gap':0.})
    if r.x is None:return None,'infeasible' if r.status==2 else 'unresolved'
    s=np.rint(r.x).astype(bool)
    if int(s.sum())!=target:return None,'unresolved'
    adjusted=g+np.where(s,-GUARD,GUARD)
    out=solve(adjusted,k,e,s)
    if out is None:return None,'unresolved'
    v,cert=out
    actual=g+k*(v-BASE)
    if np.any(actual[e&s]<=GUARD) or np.any(actual[e&~s]>-GUARD) or not np.array_equal(e&(actual>0),s):return None,'guard_failed'
    return (v,s,cert),('optimal' if r.status==0 else 'feasible_unproven')
