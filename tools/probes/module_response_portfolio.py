"""Offline allocation over measured per-slot response directions.

This solves a local *linear response* model, not native nonlinear dynamics.
Only predeclared directions and allowed owners are considered. No weight
materialization, no organism imports, no slot installation. A proposed
portfolio must pass independent native held-out and retention gates.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import numpy as np


_SCALE_FLOOR=1e-12


def _scaled_finite(a):
    mag=np.abs(a)
    return np.isfinite(a).all() and not np.any((mag>0)&(mag<_SCALE_FLOOR)) and not np.any(mag>1e8)


def _norm(x):
    a=np.asarray(x,dtype=np.float64)
    scale=float(np.max(np.abs(a))) if a.size else 0.
    return scale*float(np.linalg.norm(a/scale)) if scale>0 and math.isfinite(scale) else scale


def _matrix(x, name, columns=None):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[0]>4096 or a.shape[1]>128 or (columns is not None and a.shape[1]!=columns):
        raise ValueError(f'{name} must be a bounded 2D matrix with matching directions')
    if not _scaled_finite(a):
        raise ValueError(f'{name} is outside finite scaled diagnostic domain')
    return a


def _target(x,n):
    r=np.asarray(x,dtype=np.float64)
    if r.shape!=(n,) or not _scaled_finite(r):
        raise ValueError('target must match scaled response rows and be finite')
    return r


def _nullspace(a,rtol):
    n=a.shape[1]
    if a.shape[0]==0:return np.eye(n,dtype=np.float64),0
    # Full V is needed only for a wide matrix; never allocate a huge square U.
    _,s,vh=np.linalg.svd(a,full_matrices=a.shape[0]<n)
    rank=int(np.count_nonzero(s>(s[0]*rtol if s.size else 0.)))
    return vh[rank:].T,rank


def _trust_lsq(a,r,budget,rtol,reference_norm):
    """Solve min ||Ax-r||2 under ||x||2<=budget in a declared subspace."""
    if not a.shape[1] or budget==0:return np.zeros(a.shape[1]),0.,0
    u,s,vh=np.linalg.svd(a,full_matrices=False)
    keep=s>max(reference_norm*rtol,s[0]*rtol if s.size else 0.)
    if not keep.any():return np.zeros(a.shape[1]),0.,0
    s=s[keep]; b=(u[:,keep].T@r);v=vh[keep].T
    # Dimensionless secular multiplier λ/smax² avoids a fixed absolute
    # multiplier bracket when measured response directions are small.
    scale=float(s[0]);s=s/scale;b=b/scale
    def solution(lam):
        return v@((b/s) if lam==0 else (s*b/(s*s+lam)))
    x=solution(0.)
    if _norm(x)<=budget:return x,0.,int(len(s))
    low,high=0.,1.
    while _norm(solution(high))>budget:
        high*=2
        if not math.isfinite(high):raise ValueError('failed to bracket trust multiplier')
    for _ in range(160):
        mid=(low+high)*.5
        if _norm(solution(mid))>budget:low=mid
        else:high=mid
    return solution(high),high*scale*scale,int(len(s))


def response_portfolios(new_response, protected_response, target, groups, costs, *, budget,
                        max_groups=2, protected_atol=1e-8, rank_rtol=1e-12,
                        validation_response=None, validation_target=None):
    """Enumerate bounded slot groups with a protected response nullspace.

    Directions are columns; each group is a slot ID for one or more columns.
    Costs are declared *quadratic* coefficients (not claimed native ticks).
    Rows/targets must be normalized in declared units before invocation.
    Validation response, if supplied, is reported but never selects portfolios.
    """
    a=_matrix(new_response,'new_response');m,n=a.shape
    if not m or not n:raise ValueError('nonempty new response required')
    p=_matrix(protected_response,'protected_response',n);r=_target(target,m)
    groups=list(groups)
    if len(groups)!=n or any(not isinstance(g,str) or not g for g in groups):raise ValueError('one nonempty group ID per direction')
    names=sorted(set(groups));w=np.asarray(costs,dtype=np.float64)
    if w.shape!=(n,) or not np.isfinite(w).all() or np.any(w<1e-8) or np.any(w>1e8):raise ValueError('positive finite scaled costs required')
    if (type(max_groups) is not int or not 1<=max_groups<=min(3,len(names)) or len(names)>20
            or not math.isfinite(budget) or not 0<=budget<=1e4 or (0<budget<_SCALE_FLOOR)
            or not math.isfinite(protected_atol) or not 0<protected_atol<=1e-2
            or not math.isfinite(rank_rtol) or not 1e-15<=rank_rtol<=1e-4):raise ValueError('invalid bounded portfolio policy')
    if sum(math.comb(len(names),k) for k in range(1,max_groups+1))>2048:raise ValueError('portfolio count too large')
    va=vr=None
    if validation_response is not None or validation_target is not None:
        if validation_response is None or validation_target is None:raise ValueError('validation response and target must be paired')
        va=_matrix(validation_response,'validation_response',n);vr=_target(validation_target,va.shape[0])
    base=_norm(r);rows=[]
    for k in range(1,max_groups+1):
        for selected in itertools.combinations(names,k):
            idx=[i for i,g in enumerate(groups) if g in selected];scale=np.sqrt(w[idx])
            null,prank=_nullspace(p[:,idx]/scale,rank_rtol)
            weighted=a[:,idx]/scale
            b=weighted@null
            # Reference the pre-projection scale so roundoff left by a null
            # projection is not mistaken for a useful response direction.
            y,lam,rank=_trust_lsq(b,r,budget,rank_rtol,_norm(weighted))
            delta=np.zeros(n);delta[idx]=(null@y)/scale
            # Independent verification in the ORIGINAL declared matrices, not
            # only whitened or truncated SVD coordinates. Numerical, not interval.
            norm=_norm(np.sqrt(w)*delta);drift=_norm(p@delta);res=_norm(a@delta-r)
            valid=bool(np.isfinite(delta).all() and all(math.isfinite(x) for x in (norm,drift,res)) and norm<=budget*(1+1e-10) and drift<=protected_atol)
            row={'groups':selected,'directions':len(idx),'protected_rank':prank,'null_dimension':null.shape[1],
                 'response_rank':rank,'weighted_norm':norm,'protected_drift':drift,'residual':res,
                 'improvement_squared':base*base-res*res,'multiplier':lam,'model_verified':valid,'coefficients':delta.tolist()}
            if va is not None:row['validation_residual_observational']=_norm(va@delta-vr)
            rows.append(row)
    zero={'groups':(), 'directions':0,'protected_rank':0,'null_dimension':0,'response_rank':0,
          'weighted_norm':0.,'protected_drift':0.,'residual':base,'improvement_squared':0.,
          'multiplier':0.,'model_verified':True,'coefficients':[0.]*n}
    if va is not None:zero['validation_residual_observational']=_norm(vr)
    valid=[r for r in rows if r['model_verified']]
    best=min(valid,key=lambda z:(z['residual'],z['weighted_norm'],len(z['groups']),z['groups'])) if valid else zero
    if best['residual']>base:best=zero
    return {'zero_baseline':zero,'status':'OFFLINE_LINEAR_RESPONSE_ONLY','native_transfer_claimed':False,'target_norm':base,'budget':budget,'protected_atol':protected_atol,
            'rank_rtol':rank_rtol,'portfolio_count':len(rows),'best_model_fit':best,'rows':rows}


def demo():
    # Same response on two slots, opposite protected effects; neither can
    # move alone, but jointly their protected drift cancels.
    return response_portfolios([[1.,1.,.2]],[[1.,-1.,0.]],[1.],
        ['cortex/0','mesh','decoder_sll'],[1.,1.,1.],budget=1.,max_groups=2,
        validation_response=[[.9,.8,.2]],validation_target=[1.])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--demo',action='store_true');parser.parse_args()
    print(json.dumps(demo(),indent=2,allow_nan=False))
