"""Research-only weighted dual ridge and training-family validation.

Uses actual observed decoder coordinates; no label-dependent decoder logic.
Weights apply to training rows only. All vocabulary columns are retained.
"""
from __future__ import annotations
import math
import torch

LAMBDAS=(.0001,.001,.01,.1,1.,10.)
WEIGHTS=((1.,1.,1.),(2.,1.,.5),(1.,1.,.25),(.5,1.,2.))
def _check(x,y):
    if (x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not len(x) or not torch.isfinite(x).all() or not torch.isfinite(y).all()):raise ValueError("invalid observed ridge rows")
@torch.no_grad()
def solve(x,y,ridge,weights=None):
    _check(x,y)
    if not math.isfinite(ridge) or ridge<=0:raise ValueError("positive ridge required")
    x=x.double();y=y.double()
    if weights is not None:
        if weights.shape!=(len(x),) or not torch.isfinite(weights).all() or not (weights>0).all():raise ValueError("positive finite training row weights required")
        d=(weights.double()/weights.double().mean()).sqrt()[:,None];x=x*d;y=y*d
    k=x@x.T;return x.T@torch.linalg.solve(k+ridge*torch.eye(len(x),dtype=x.dtype,device=x.device),y)
@torch.no_grad()
def gcv(x,y):
    _check(x,y);x=x.double();y=y.double();k=x@x.T;s,u=torch.linalg.eigh(k);s=s.clamp_min(0);c=u.T@y;rows=[]
    for l in LAMBDAS:
        shrink=s/(s+l);res=(1-shrink)[:,None]*c
        value=float(res.square().sum()/len(x)/(1-shrink.mean()).square())
        rows.append(dict(ridge=l,gcv=value,effective_df=float(shrink.sum())))
    return min(rows,key=lambda r:(r["gcv"],-r["ridge"])),rows
@torch.no_grad()
def group_validate(x,y,positions,groups):
    _check(x,y)
    if positions.shape!=(len(x),) or positions.dtype!=torch.long or not ((positions>=0)&(positions<=2)).all() or len(groups)!=len(x) or len(set(groups))<2:raise ValueError("disjoint training-family labels required")
    rows=[];labels=y.argmax(1)
    for l in LAMBDAS:
        for w in WEIGHTS:
            totals=torch.zeros(3,dtype=torch.long);correct=torch.zeros(3,dtype=torch.long);loss=0.
            for grp in sorted(set(groups)):
                mask=torch.tensor([g==grp for g in groups]);tr=~mask
                weights=torch.tensor(w,dtype=torch.float64)[positions[tr]]
                proj=solve(x[tr],y[tr],l,weights)
                pred=x[mask].double()@proj
                for pos in range(3):
                    at=positions[mask]==pos;totals[pos]+=int(at.sum());correct[pos]+=int((pred.argmax(1)[at]==labels[mask][at]).sum())
                loss+=float((pred-y[mask]).square().sum())
            if not (totals>0).all():raise ValueError("missing training-fold positions")
            rows.append(dict(ridge=l,weights=list(w),correct=correct.tolist(),totals=totals.tolist(),macro_accuracy=float((correct.double()/totals).mean()),loss=loss/len(x)))
    return max(rows,key=lambda r:(r["macro_accuracy"],r["correct"][0],-r["loss"],r["ridge"])),rows
