"""Detached convex metric for fixed HMT source geometry (M415).
32 nonnegative per-plane coefficients, total weight conserved. Rotationally
invariant within each 2D plane; no coordinate migration or native weights.
FIT alone chooses candidate; CAL and old source evidence are vetoes only.
This is a numerical source-address ranking metric, not semantic admission.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from ziwago.core import harmonic_microzones as h

D=32
TOL=1e-12
@dataclass(frozen=True)
class MetricProposal:
    weights: tuple[float,...]
    candidate: tuple[float,...]
    status: str
    fit_gain: int
    cal_gain: int
    fit_lost: int
    cal_lost: int
    protected_lost: int

def plane_gap(x,y,z):
    p,q,r=(h.encode(v).reshape(-1,D,2) for v in (x,y,z))
    return ((p-r)**2-(p-q)**2).sum(-1)

def source_rows(x,y,z):
    exact=h.sparse_overlap(x,y).sum(-1)-h.sparse_overlap(x,z).sum(-1)
    good=exact!=0
    return plane_gap(x,y,z)[good]*np.sign(exact[good,None])/(2*np.abs(exact[good,None]))

def _panel(x):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=D or not np.isfinite(a).all() or len(a)==0:raise ValueError('finite nonempty [n,32] source margin panel required')
    return a

def _checks(panel,w,ratio):
    before=panel.sum(-1);after=panel@w;old=before>TOL;new=after>TOL
    return int((~old&new).sum()),int((old&~new).sum()),bool(np.all(after[old]+TOL>=ratio*before[old]))

def fit_metric(fit,cal,protected,*,ratio=.5,radius=.75,target=1/32):
    """Solve capped FIT-utility LP, then require independent CAL and retention.
    a_i is signed margin divided by exact sparse distance gap. Maximize
    sum(min(a_i @ w, target)) minus L1 distance from the fixed metric.
    Old FIT margins all retain at least ratio; sum(w)=32, w in [1-r,1+r].
    A CAL failure returns exact identity metric, never searches CAL.
    """
    f,c,p=map(_panel,(fit,cal,protected));n=len(f)
    if not (0<ratio<=1 and 0<radius<1 and np.isfinite(target) and target>0):raise ValueError('invalid metric policy')
    eye=np.eye(D);old=f.sum(-1)>TOL
    # Variables [w (32), capped margin(n), |w-1|(32)]
    objective=np.r_[np.zeros(D),-np.ones(n)/n,np.full(D,1e-4/D)]
    U=np.concatenate((np.c_[-f,np.eye(n),np.zeros((n,D))],np.c_[-f[old],np.zeros((old.sum(),n+D))],np.c_[eye,np.zeros((D,n)),-eye],np.c_[-eye,np.zeros((D,n)),-eye]))
    b=np.r_[np.zeros(n),-ratio*f[old].sum(-1),np.ones(D),-np.ones(D)]
    result=linprog(objective,A_ub=U,b_ub=b,A_eq=np.r_[np.ones(D),np.zeros(n+D)][None,:],b_eq=[D],bounds=[(1-radius,1+radius)]*D+[(None,target)]*n+[(0,None)]*D,method='highs')
    if not result.success:raise RuntimeError('bounded metric optimization failed')
    w=np.asarray(result.x[:D]);identity=np.ones(D)
    if abs(w.sum()-D)>1e-8 or np.any(w<1-radius-1e-9) or np.any(w>1+radius+1e-9):raise RuntimeError('coefficient bound failed')
    fg,fl,fr=_checks(f,w,ratio);cg,cl,cr=_checks(c,w,ratio);pg,pl,pr=_checks(p,w,ratio)
    status='selected'
    if fl or not fr or fg==0:status='fit_rejected'
    elif cl or not cr or cg==0:status='cal_rejected'
    elif pl or not pr:status='retention_rejected'
    return MetricProposal(tuple(w if status=='selected' else identity),tuple(w),status,fg,cg,fl,cl,pl)
