"""Exact ideal shared-minimum and normalized gap extrema on independent boxes."""
from fractions import Fraction as F
import numpy as np
from .candidate_set_calibration import CandidateSetCalibration
from .interval_candidate_set import IntervalCandidateSet,lift_candidate_set
def _f(x):return F.from_float(float(x))
_U=F(1,1<<52)
_FLOOR=_f(1e-12)

def _ratio(gap,total,n):
    return n*gap/max(n*_FLOOR,total)

def _ideal_normalized(i,L,H):
    n=len(L)
    if n==1:return F(0),F(0)
    upper_m=min(H);lo=None;hi=None
    for j in range(n):
        low_m=L[j]
        if low_m>upper_m:continue
        if j==i:
            lo=F(0);hi=max(F(0),hi or F(0));continue
        points=sorted({low_m,upper_m,*(v for v in L if low_m<v<upper_m)})
        def shape(m,upper):
            # For fixed true minimum m, monotonic in candidate gap and in
            # sum of other nonnegative gaps even with positive floor.
            x=H[i]if upper else max(L[i],m)
            gap=x-m
            other=sum(((max(L[k],m)if upper else H[k])-m for k in range(n)if k not in (i,j)),F(0))
            return gap,gap+other
        for direction in (False,True):
            candidates=set(points)
            for a,b in zip(points,points[1:]):
                _,ta=shape(a,direction);_,tb=shape(b,direction);floor=n*_FLOOR
                # Ratio linear-fractional on each segment except denominator
                # floor crossing, also an extremum candidate.
                if (ta-floor)*(tb-floor)<0:
                    candidates.add(a+(b-a)*(floor-ta)/(tb-ta))
            extrema=[_ratio(*shape(m,direction),n)for m in candidates]
            if direction:
                v=max(extrema);hi=v if hi is None else max(hi,v)
            else:
                v=min(extrema);lo=v if lo is None else min(lo,v)
    if lo is None or hi is None:raise ValueError('no feasible minimum in valid score box')
    return lo,hi

def correlated_gap_bounds(lower,upper,mode):
    if mode not in ('gap','normalized_gap')or type(lower)is not tuple or type(upper)is not tuple or not 1<=len(lower)==len(upper)<=32 or any(not np.isfinite(l)or not np.isfinite(h)or l>h or max(abs(l),abs(h))>1e12 for l,h in zip(lower,upper)):
        raise ValueError('bounded finite explicit score boxes')
    L=tuple(map(_f,lower));H=tuple(map(_f,upper));n=len(L)
    # Differences are nonnegative and formed from actual binary64 scores;
    # normal subtraction, positive summation, division each relative
    # rounding. Generous operation-count multiplier plus tiny subnormal
    # additive bound; floor prevents an unbounded denominator error.
    gamma=(128*n+64)*_U;tiny=F(1,10**260)
    result=[]
    for i in range(n):
        if n==1:a=b=F(0)
        elif mode=='gap':
            a=max(F(0),L[i]-min(H[j]for j in range(n)if j!=i))
            b=max(F(0),H[i]-min(L[j]for j in range(n)if j!=i))
        else:a,b=_ideal_normalized(i,L,H)
        lo=max(F(0),a*(1-gamma)-tiny);hi=b*(1+gamma)+tiny
        # exact dyadic conversion outward; nonnegative lower clipped.
        result.append((max(0.,float(np.nextafter(float(lo),-np.inf))),float(np.nextafter(float(hi),np.inf))))
    return tuple(result)

def lift_correlated_candidate_set(calibration,*,candidates,lower,upper):
    base=lift_candidate_set(calibration,candidates=candidates,lower=lower,upper=upper)
    if base.exact_numeric_set or base.status=='unresolved_candidate_inventory'or calibration.mode=='rank'or len(candidates)>32 or calibration.threshold is None:return base
    ranges=correlated_gap_bounds(lower,upper,calibration.mode);t=calibration.threshold
    possible=tuple(c for c,(l,h)in zip(candidates,ranges)if c in base.possible and l<=t)
    certain=tuple(c for c,(l,h)in zip(candidates,ranges)if c in base.guaranteed_numeric_inclusion or h<=t)
    if not set(certain)<=set(possible):raise ValueError('correlated interval set inconsistency')
    return IntervalCandidateSet('exact_numeric_set_only'if possible==certain else'bounded_numeric_candidate_set',possible,certain,possible==certain,calibration.identity_sha)
