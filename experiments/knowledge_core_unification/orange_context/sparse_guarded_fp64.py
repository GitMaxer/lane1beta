"""Qualified CPU FP64 waterfill grouped rival arithmetic, detached only.

Exact source parent d87e8a23eccb198bdfbaa29c7ff1f97164de2b7e (Orange10S).
Original branch evidence unchanged. Only the actual native waterfill face:
FP32 current scores, int64 labels, FP64 projected direction and h, CPU.
This is prospective affine admission; actual rounded W write/postcheck remain
a separate caller-owned native transaction, never authorized by this scalar.

Exact group reduction for the full-vocabulary rank-one margin guard.
For h_j=0, all unchanged competitors have the same adverse slope for a
witness; only their strongest current score matters. Every changed column
is still checked separately. No shortlist approximation or dense slope matrix.
"""
from __future__ import annotations
import math
import torch

ORIGINAL_SHA="ede04a6675d051d1c90c4fd8b0166f452bf73aebb9cbcfe982b7b04c2df08e86"
DENSE_SHA="fcd997db94ef8c8d541954fea54e52284f9a39687a1da84670b355c988f1dde1"
def _finite_control(x):return type(x) in (int,float) and math.isfinite(x) and 0<=x<=1e100
def _require(ok,why):
    if not ok:raise ValueError(why)
def _exact_cpu(t,dtype):
    return type(t) is torch.Tensor and t.device.type=="cpu" and t.dtype==dtype and t.layout==torch.strided


@torch.no_grad()
def sparse_guarded_scale_fp64(old_scores, labels, projected, h, floor=.05,tolerance=2e-6):
    _require(_exact_cpu(old_scores,torch.float32) and _exact_cpu(labels,torch.int64)
             and _exact_cpu(projected,torch.float64) and _exact_cpu(h,torch.float64),
             "exact CPU FP32 scores/int64 labels/FP64 waterfill h and projected direction required")
    _require(old_scores.ndim==2 and 0<=len(old_scores)<=256 and 2<=old_scores.shape[1]<=50257
             and labels.shape==(len(old_scores),) and projected.shape==(len(labels),)
             and h.shape==(old_scores.shape[1],),"bounded historical margin geometry")
    _require(_finite_control(floor) and _finite_control(tolerance),"finite nonnegative floor/tolerance")
    # Conservative numerical face: all possible FP64 differences, products
    # and guarded division are representable. Actual FP32 scores are bounded
    # by their dtype; h/projected vectors never need a dense slope allocation.
    _require(bool(torch.isfinite(old_scores).all()) and
             bool(torch.isfinite(projected).all()) and bool((projected.abs()<=1e100).all())
             and bool(torch.isfinite(h).all()) and bool((h.abs()<=1e100).all()),
             "nonfinite or unqualified extreme historical geometry")
    if len(labels)==0:return 1.,torch.empty(0,dtype=torch.float64),torch.empty(0,dtype=torch.bool)
    y=labels;i=torch.arange(len(y),device=old_scores.device)
    if bool((y<0).any() or (y>=old_scores.shape[1]).any()):raise ValueError('invalid labels')
    target=old_scores[i,y].double();other=old_scores.detach().clone();other[i,y]=-torch.inf
    gap=target-other.max(1).values.double();positive=gap>0.;floors=torch.minimum(gap,torch.full_like(gap,floor));projection=projected;hy=h[y]
    changed=torch.where(h!=0)[0];alpha=1.
    if len(changed):
        # For explicitly touched rivals use the exact same double operations
        # as the dense guard; the witness's own label never competes.
        rival_score=old_scores[:,changed].double();g=target[:,None]-rival_score
        slope=projection[:,None]*(hy[:,None]-h[changed][None,:]);adverse=(slope<0)&positive[:,None]&(changed[None,:]!=y[:,None])
        allowed=torch.where(adverse,(g-floors[:,None]+tolerance)/(-slope).clamp_min(1e-30),torch.inf);alpha=min(alpha,float(allowed.min()))
        other[:,changed]=-torch.inf
    # For all untouched rivals h_j=0, common slope and minimum gap
    # occur at the greatest original competitor. Include it if present.
    best=other.max(1).values.double();g=target-best;slope=projection*hy;adverse=(slope<0)&positive&torch.isfinite(best)
    reduced=torch.where(adverse,(g-floors+tolerance)/(-slope).clamp_min(1e-30),torch.inf)
    alpha=min(alpha,float(reduced.min()));return min(1.,max(0.,alpha)),floors,positive

@torch.no_grad()
def rounded_full_vocabulary_ok(post_scores,labels,floors,positive,actual_norm,budget):
    """Separate data-only rounded candidate check; does not write or rollback W.

    Caller must supply actual post-write FP32 scores on every prior physical
    row, complete ordered vocabulary, and measured rounded update norm from
    the real candidate. The original owner transaction retains rollback and
    source authorization; a True result is not retention proof.
    """
    _require(_exact_cpu(post_scores,torch.float32) and _exact_cpu(labels,torch.int64)
             and _exact_cpu(floors,torch.float64) and _exact_cpu(positive,torch.bool),
             "exact rounded physical read receipts")
    _require(post_scores.ndim==2 and 0<=len(post_scores)<=256 and 2<=post_scores.shape[1]<=50257
             and labels.shape==floors.shape==positive.shape==(len(post_scores),)
             and bool(torch.isfinite(post_scores).all()) and bool(torch.isfinite(floors).all())
             and bool(((labels>=0)&(labels<post_scores.shape[1])).all())
             and _finite_control(actual_norm) and _finite_control(budget),"invalid rounded receipt")
    if actual_norm>budget+2e-6:return False
    if not bool(positive.any()):return True
    s=post_scores.double();i=torch.arange(len(labels))
    target=s[i,labels];s[i,labels]=-torch.inf
    current=target-s.max(1).values
    return not bool(((current[positive]<floors[positive]-4e-6)|(current[positive]<=0)).any())
