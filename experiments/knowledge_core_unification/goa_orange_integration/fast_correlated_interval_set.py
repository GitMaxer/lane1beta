"""Conservative vectorized normalized-gap extrema; detached numeric only."""
import numpy as np
from .correlated_interval_set import correlated_gap_bounds
from .interval_candidate_set import IntervalCandidateSet,lift_candidate_set

_FLOOR=1e-12

def fast_normalized_gap_bounds(lower,upper):
    if type(lower)is not tuple or type(upper)is not tuple or not 1<=len(lower)==len(upper)<=32 or any(not np.isfinite(l)or not np.isfinite(h)or l>h or max(abs(l),abs(h))>1e12 for l,h in zip(lower,upper)):
        raise ValueError('bounded finite explicit score boxes')
    n=len(lower)
    if n==1:return ((0.,0.),)
    L0=np.asarray(lower,dtype=np.float64);H0=np.asarray(upper,dtype=np.float64)
    offset=float(L0.min());span=max(float(H0.max()-offset),_FLOOR)
    # Exact-real transformed endpoints enclosed using directed nextafter after
    # each subtraction/division of finite binary64 operands.
    L=np.maximum(0.,np.nextafter(np.nextafter(L0-offset,-np.inf)/span,-np.inf))
    H=np.nextafter(np.nextafter(H0-offset,np.inf)/span,np.inf)
    flo=np.nextafter(_FLOOR/span,-np.inf);fhi=np.nextafter(_FLOOR/span,np.inf)
    if not np.isfinite(np.r_[L,H,flo,fhi]).all()or flo<=0:return correlated_gap_bounds(lower,upper,'normalized_gap',engine='sweep')
    mhi=float(H.min());mlo=float(L.min());points=np.unique(np.r_[mlo,mhi,L[(L>=mlo)&(L<=mhi)]])
    N=len(points)
    # Positive normalized endpoint differences. Conservative additive error
    # bounds in translated coordinates, with relative score-gap/ratio pad
    # at final output for actual original binary64 mean/division.
    eps=np.finfo(float).eps;pad=(256*n+128)*eps
    gap_hi=np.maximum(0.,H[:,None]-points[None,:]);gap_lo=np.maximum(0.,L[:,None]-points[None,:])
    # Vectorized max case: i at U_i; other low scores clamped at m.
    # Avoid cancellation in sum excluding i, using masked nonnegative terms.
    exclude=np.arange(n)[:,None]!=np.arange(n)[None,:]
    rest=np.einsum('ik,km->im',exclude.astype(float),gap_lo)
    total=gap_hi+rest
    denom_lo=np.maximum(0.,total-pad);num_hi=gap_hi+pad
    uf=np.where(denom_lo>0,np.minimum(n,n*num_hi/np.maximum(denom_lo,1e-300)),float(n))
    ug=np.minimum(n,num_hi/flo)
    uval=np.minimum(uf,ug)
    # Valid m if another endpoint may be the minimum. All H >= mhi.
    other_min=np.array([np.min(np.delete(L,i))for i in range(n)])
    valid=points[None,:]>=other_min[:,None]
    upper_val=np.max(np.where(valid,uval,0.),axis=1)
    if N>1:
        # max min(f,g) over a linear-fractional interval bounded by min
        # of endpoint maxima. This remains conservative at floor crossing.
        valid_seg=valid[:,:-1]&valid[:,1:]
        seg=np.minimum(np.maximum(uf[:,:-1],uf[:,1:]),np.maximum(ug[:,:-1],ug[:,1:]))
        upper_val=np.maximum(upper_val,np.max(np.where(valid_seg,seg,0.),axis=1))
    # Minimum if i cannot itself be min. For interval starting at m, choose
    # feasible j of smallest U_j, forcing that j gap to zero, all others U.
    low_val=np.zeros(n)
    for i in np.flatnonzero(L>mhi):
        vals=[]
        # All original intervals with L_j <= point are feasible other
        # minima for i whose L_i > global mhi. Keep j at interval's left.
        for k,m in enumerate(points):
            feasible=np.flatnonzero(L<=m)
            if not len(feasible):continue
            j=int(feasible[np.argmin(H[feasible])])
            endpoints=(k,k+1)if k+1<N else(k,)
            use=np.ones(n,bool);use[[i,j]]=False
            for z in endpoints:
                num=max(0.,gap_lo[i,z]-pad);den=gap_lo[i,z]+gap_hi[use,z].sum()+pad
                vals.append(min(n*num/max(den,1e-300),num/fhi))
        low_val[i]=min(vals)if vals else 0.
    # Outward relative padding for numeric score-gap calculation and output.
    rel=(256*n+128)*eps
    low_val=np.maximum(0.,np.nextafter(low_val*(1-rel)-1e-260,-np.inf));upper_val=np.nextafter(np.minimum(n,upper_val)*(1+rel)+1e-260,np.inf)
    if not np.isfinite(np.r_[low_val,upper_val]).all()or (low_val>upper_val).any():return correlated_gap_bounds(lower,upper,'normalized_gap',engine='sweep')
    return tuple(zip(map(float,low_val),map(float,upper_val)))

def lift_fast_correlated_candidate_set(calibration,*,candidates,lower,upper):
    base=lift_candidate_set(calibration,candidates=candidates,lower=lower,upper=upper)
    if base.exact_numeric_set or base.status=='unresolved_candidate_inventory'or calibration.mode!='normalized_gap'or len(candidates)>32 or calibration.threshold is None:
        return base
    ranges=fast_normalized_gap_bounds(lower,upper);t=calibration.threshold
    possible=tuple(c for c,(l,h)in zip(candidates,ranges)if c in base.possible and l<=t)
    certain=tuple(c for c,(l,h)in zip(candidates,ranges)if c in base.guaranteed_numeric_inclusion or h<=t)
    if not set(certain)<=set(possible):raise ValueError('correlated fast interval set inconsistency')
    return IntervalCandidateSet('exact_numeric_set_only'if possible==certain else'bounded_numeric_candidate_set',possible,certain,possible==certain,calibration.identity_sha)
