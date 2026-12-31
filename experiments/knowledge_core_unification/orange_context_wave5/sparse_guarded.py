"""Exact group reduction for the full-vocabulary rank-one margin guard.
For h_j=0, all unchanged competitors have the same adverse slope for a
witness; only their strongest current score matters. Every changed column
is still checked separately. No shortlist approximation or dense slope matrix.
"""
from __future__ import annotations
import torch

@torch.no_grad()
def sparse_guarded_scale(old_scores, labels, projected, h, floor=.05,tolerance=2e-6):
    if old_scores.ndim!=2 or labels.shape!=(len(old_scores),) or projected.shape!=(len(labels),) or h.shape!=(old_scores.shape[1],):
        raise ValueError('invalid historical margin geometry')
    if len(labels)==0:return 1.,torch.empty(0,dtype=torch.float64),torch.empty(0,dtype=torch.bool)
    if not bool(torch.isfinite(old_scores).all() and torch.isfinite(projected).all() and torch.isfinite(h).all()):raise ValueError('nonfinite historical geometry')
    y=labels.to(old_scores.device);i=torch.arange(len(y),device=old_scores.device)
    if bool((y<0).any() or (y>=old_scores.shape[1]).any()):raise ValueError('invalid labels')
    target=old_scores[i,y].double();other=old_scores.detach().clone();other[i,y]=-torch.inf
    gap=target-other.max(1).values.double();positive=gap>0.;floors=torch.minimum(gap,torch.full_like(gap,floor));h=h.double();projection=projected.double();hy=h[y]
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
