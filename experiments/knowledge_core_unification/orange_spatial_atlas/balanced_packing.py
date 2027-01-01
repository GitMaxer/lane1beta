"""A05: balanced integer apportionment under exact locality inequalities."""
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from .retentive_weights import Q,quantize,unpack


def balanced_quantize(weights,protected,*,ratio=1.):
    """First try deterministic largest remainder, then optimize bounded
    floor/ceil choice in integer space. Solver output never bypasses exact
    sum/positive-anchor/protection checks. No change of guard policy.
    """
    default,ok=quantize(weights,protected,ratio=ratio)
    if ok:return default,True,"largest_remainder"
    w=np.asarray(weights,dtype=float);P=np.asarray(protected)
    raw=w*Q;base=np.floor(raw).astype(np.int64);frac=raw-base
    n=Q-base.sum()
    # cost is the L1 error change incurred by rounding a coordinate up.
    cost=1.-2*frac
    minimum=np.full(32,7);minimum[:5]=328
    lo=np.maximum(minimum-base,0);hi=np.minimum(65535-base,1)
    if np.any(lo>hi):return default,False,"floor_bound_refused"
    target=np.ceil(ratio*P.sum(1)*2048).astype(np.int64)
    M=np.vstack((np.ones(32),P.astype(float)))
    bottom=np.r_[n,target-P@base];top=np.r_[n,np.full(len(P),np.inf)]
    sol=milp(cost,integrality=np.ones(32),bounds=Bounds(lo,hi),
        constraints=LinearConstraint(M,bottom,top),options={"time_limit":1.0})
    if not sol.success or sol.x is None:return default,False,"integer_refused"
    inc=np.rint(sol.x).astype(np.int64)
    if np.any(abs(sol.x-inc)>1e-6) or np.any(inc<lo)or np.any(inc>hi):
        return default,False,"noninteger_refused"
    c=base+inc
    if np.any(c<0) or np.any(c>65535):return default,False,"range_refused"
    try:unpack(c.astype("<u2"),P,ratio=ratio)
    except ValueError:return default,False,"guard_refused"
    return c.astype("<u2"),True,"balanced"


def repaired_quantize(weights,protected,*,ratio=1.,radius=8):
    """Bounded integer L1 correction around continuous solution. Try exact
    floor/ceil first. The repair never moves any weight more than
    radius/Q (up to one floor unit), and retains the same integer guard.
    """
    default,ok,method=balanced_quantize(weights,protected,ratio=ratio)
    if ok:return default,True,method
    if type(radius)is not int or not 1<=radius<=32:raise ValueError("fixed bounded integer repair")
    w=np.asarray(weights,dtype=float);P=np.asarray(protected)
    raw=w*Q;base=np.floor(raw).astype(np.int64);frac=raw-base
    n=Q-base.sum();minimum=np.full(32,7);minimum[:5]=328
    lo=np.maximum(minimum-base,-radius);hi=np.minimum(65535-base,radius)
    if np.any(lo>hi):return default,False,"repair_bound_refused"
    # variables integer increments z and continuous absolute slack s.
    I=np.eye(32);O=np.zeros((len(P)+1,32))
    M=np.vstack((np.c_[np.vstack((np.ones(32),P.astype(float))),O],
                 np.c_[I,-I],np.c_[-I,-I]))
    target=np.ceil(ratio*P.sum(1)*2048).astype(np.int64)
    bottom=np.r_[n,target-P@base,np.full(64,-np.inf)]
    top=np.r_[n,np.full(len(P),np.inf),frac,-frac]
    sol=milp(np.r_[np.zeros(32),np.ones(32)],integrality=np.r_[np.ones(32),np.zeros(32)],
        bounds=Bounds(np.r_[lo,np.zeros(32)],np.r_[hi,np.full(32,np.inf)]),
        constraints=LinearConstraint(M,bottom,top),options={"time_limit":1.0})
    if not sol.success or sol.x is None:return default,False,"repair_refused"
    inc=np.rint(sol.x[:32]).astype(np.int64)
    if np.any(abs(sol.x[:32]-inc)>1e-6)or np.any(inc<lo)or np.any(inc>hi):
        return default,False,"repair_noninteger"
    c=base+inc
    if np.any(c<0)or np.any(c>65535):return default,False,"repair_range"
    try:unpack(c.astype("<u2"),P,ratio=ratio)
    except ValueError:return default,False,"repair_guard"
    return c.astype("<u2"),True,"repaired"
