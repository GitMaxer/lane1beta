"""Target-blind local sensory source reliability fusion from actual native cues."""
from __future__ import annotations
import math
import torch

RAW_ONLY=(1.,0.,0.,0.)
# Fixed design grid; fit threshold/margin and weights on development owners only.
FUSION_WEIGHTS=(
    (.9,.1,0.,0.),(.9,0.,.1,0.),(.9,0.,0.,.1),
    (.8,.2,0.,0.),(.8,0.,.2,0.),(.8,0.,0.,.2),
    (.7,.1,.1,.1),(.6,.2,.1,.1),(.6,0.,.2,.2),
    (.5,.25,.125,.125),
)


def valid_weights(weights):
    return (type(weights) is tuple and len(weights)==4
        and all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1 for x in weights)
        and weights[0]>=.5 and abs(math.fsum(weights)-1.)<1e-12)


def _cos(a,b):
    # Same exact native raw anchor cosine semantics.
    x=a.detach().double().flatten();y=b.detach().double().flatten()
    if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError("Invalid actual sensory cosine pair")
    den=float(x.norm()*y.norm())
    if not math.isfinite(den) or den<=0:return -1.
    v=float(torch.dot(x,y))/den
    return max(-1.,min(1.,v)) if math.isfinite(v) else -1.


def _support(a,b):
    if a.numel()!=b.numel() or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Invalid actual sensory support pair")
    x=a.detach().flatten()>0;y=b.detach().flatten()>0
    union=int(torch.count_nonzero(x|y))
    # Missing joint activity is no evidence, not perfect agreement.
    return 2.*float(torch.count_nonzero(x&y))/union-1. if union else -1.


def observed_modal_scores(raw,ec,dg,ca3,anchors,episodes):
    """Only original input and witnessed EC/DG/CA3 bank; no target or label."""
    scores=[]
    for eid,(i,entry,_) in sorted(anchors.items()):
        row=episodes[i]
        scores.append((eid,(_cos(raw,entry["input"]),_cos(ec,row[0]),_support(dg,row[1]),_support(ca3,row[2]))))
    return scores


def rank_modal(rows,weights):
    if not valid_weights(weights):raise ValueError("Bounded nonnegative sensory reliability weights")
    if any(len(x)!=4 or any(not math.isfinite(v) or not -1.<=v<=1. for v in x) for _,x in rows):
        raise ValueError("Invalid witnessed native modality scores")
    # CPython 3.11 naive sum and 3.12+ compensated sum differ at exact
    # calibration thresholds (e.g. .7+.1+.1+.1). Make the four-term
    # FP64 score explicit; do not loosen decision floors or tie guards.
    return sorted(((eid,math.fsum(w*v for w,v in zip(weights,x,strict=True))) for eid,x in rows),key=lambda p:(-p[1],p[0]))
