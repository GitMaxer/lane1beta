"""Conservative detached candidate-set lift of explicit numeric score intervals."""
from dataclasses import dataclass,field
from fractions import Fraction as F
import numpy as np
from .candidate_set_calibration import CandidateSetCalibration,apply_candidate_set
def _f(x):return F.from_float(float(x))
_U=F(1,1<<52)
_FLOOR=_f(1e-12)

@dataclass(frozen=True)
class IntervalCandidateSet:
    status:str
    possible:tuple
    guaranteed_numeric_inclusion:tuple
    exact_numeric_set:bool
    calibration_sha:str
    factual_match_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

def lift_candidate_set(calibration,*,candidates,lower,upper):
    if type(calibration)is not CandidateSetCalibration or calibration.mode not in ('rank','gap','normalized_gap')or type(candidates)is not tuple or not 1<=len(candidates)<=256 or any(type(v)is not str or not 1<=len(v)<=256 for v in candidates)or len(set(candidates))!=len(candidates):
        raise ValueError('typed explicit finite candidate inventory')
    if type(lower)is not tuple or type(upper)is not tuple or len(lower)!=len(candidates)or len(upper)!=len(candidates):raise ValueError('one explicit interval per candidate')
    if any((l is None)!=(h is None)for l,h in zip(lower,upper)):raise ValueError('complete interval or unresolved candidate')
    for l,h in zip(lower,upper):
        if l is not None and (not np.isfinite(l)or not np.isfinite(h)or abs(l)>1e12 or abs(h)>1e12 or l>h):raise ValueError('finite ordered score interval')
    t=calibration.threshold
    # A refused relation is not a numeric candidate, even if an insufficient
    # calibration policy would otherwise return the full finite numeric set.
    if any(l is None for l in lower):return IntervalCandidateSet('unresolved_candidate_inventory',candidates,(),False,calibration.identity_sha)
    if t is None:return IntervalCandidateSet('insufficient_groups_full_set',candidates,candidates,True,calibration.identity_sha)
    if not np.isfinite(t)or t<0:raise ValueError('finite nonnegative calibration threshold')
    if all(l==h for l,h in zip(lower,upper)):
        r=apply_candidate_set(calibration,candidates=candidates,distances=lower)
        return IntervalCandidateSet('exact_numeric_set_only',r.candidates,r.candidates,True,calibration.identity_sha)
    L=tuple(map(_f,lower));H=tuple(map(_f,upper));T=_f(t);possible=[];certain=[]
    if calibration.mode=='rank':
        if int(t)!=t or t<1:raise ValueError('integer worst rank threshold')
        k=int(t)
        for i,c in enumerate(candidates):
            always_less=sum(h<L[i]for j,h in enumerate(H)if j!=i)
            maybe_less=sum(l<H[i]for j,l in enumerate(L)if j!=i)
            if always_less<k:possible.append(c)
            if maybe_less<k:certain.append(c)
    else:
        # Exact ideal difference interval and conservative finite float
        # subtraction/summation slack, as used by the detached numerical score-gap.
        pad=64*_U*max(F(1),max(abs(v)for v in (*L,*H)))
        mlo=min(L);mhi=min(H)
        gl=tuple(max(F(0),l-mhi-pad)for l in L);gh=tuple(max(F(0),h-mlo+pad)for h in H)
        if calibration.mode=='normalized_gap':
            n=len(L);denlo=max(_FLOOR,sum(gl,F(0))/n-pad);denhi=max(_FLOOR,sum(gh,F(0))/n+pad)
            # Round ratio conservatively; relative pad exceeds one division ulp.
            gl=tuple(max(F(0),(v/denhi)*(1-16*_U)-F(1,10**280))for v in gl)
            gh=tuple((v/denlo)*(1+16*_U)+F(1,10**280)for v in gh)
        possible=[c for c,lo in zip(candidates,gl)if lo<=T];certain=[c for c,hi in zip(candidates,gh)if hi<=T]
    p=tuple(possible);g=tuple(certain)
    if not set(g)<=set(p):raise ValueError('interval set inclusion mismatch')
    return IntervalCandidateSet('exact_numeric_set_only'if p==g else'bounded_numeric_candidate_set',p,g,p==g,calibration.identity_sha)
