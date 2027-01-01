"""Experimental source-paired acquisition of unknown monomial phase operators.

An operator fit uses paired observations, never a desired answer at execution.
Independent CAL pairs qualify it. A non-unique assignment abstains.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy.optimize import linear_sum_assignment
from .phasors import PhasePermutation,fit_phase_permutation

def paired(x,y):
    x=np.asarray(x,dtype=np.complex128);y=np.asarray(y,dtype=np.complex128)
    if x.ndim!=2 or x.shape!=y.shape or x.shape[0]<2 or x.shape[1]<2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('at least two finite paired observations required')
    return x,y

def row_keys(x):
    return [sha256(np.ascontiguousarray(r).tobytes()).hexdigest() for r in x]

def relative_error(actual,pred):
    return float(np.linalg.norm(actual-pred)/max(np.linalg.norm(actual),1e-12))

@dataclass(frozen=True)
class Acquisition:
    operator:PhasePermutation|None
    status:str
    assignment_score:float
    assignment_gap:float
    calibration_error:float|None
    fit_count:int
    calibration_count:int
    fit_source_digest:str
    cal_source_digest:str

def acquire(fit_x,fit_y,cal_x,cal_y,*,fit_gain=False,min_gap=.08,max_cal_error=.35):
    x,y=paired(fit_x,fit_y);cx,cy=paired(cal_x,cal_y)
    if x.shape[1]!=cx.shape[1] or not np.isfinite([min_gap,max_cal_error]).all() or min(min_gap,max_cal_error)<0:
        raise ValueError('width or qualification threshold mismatch')
    k,l=row_keys(x),row_keys(cx)
    if len(set(k))!=len(k) or len(set(l))!=len(l) or set(k)&set(l):
        raise ValueError('duplicate or reused source')
    a=sha256(''.join(k).encode()).hexdigest();b=sha256(''.join(l).encode()).hexdigest()
    d=x.shape[1]
    denom=np.linalg.norm(y,axis=0)[:,None]*np.linalg.norm(x,axis=0)[None,:]
    if np.any(denom<=1e-15):
        return Acquisition(None,'unsupported',0.,0.,None,len(x),len(cx),a,b)
    score=np.abs(y.conj().T@x)/denom
    rows,p=linear_sum_assignment(score,maximize=True)
    total=score[rows,p].sum()
    # Find true runner-up among all distinct permutations. Every alternative
    # excludes at least one edge of the best assignment.
    rival=-np.inf
    for j in rows:
        s=score.copy();s[j,p[j]]=-np.inf
        rr,pp=linear_sum_assignment(s,maximize=True)
        rival=max(rival,float(s[rr,pp].sum()))
    gap=float(total-rival)
    if gap<min_gap:
        return Acquisition(None,'ambiguous',float(total/d),gap,None,len(x),len(cx),a,b)
    try: op=fit_phase_permutation(x,y,p,fit_gain=fit_gain)
    except ValueError:return Acquisition(None,'unsupported',float(total/d),gap,None,len(x),len(cx),a,b)
    err=relative_error(cy,op.apply(cx))
    if err>max_cal_error:
        return Acquisition(None,'calibration_refused',float(total/d),gap,err,len(x),len(cx),a,b)
    return Acquisition(op,'qualified',float(total/d),gap,err,len(x),len(cx),a,b)
