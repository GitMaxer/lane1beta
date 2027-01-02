"""Exact strict pairwise rank-boundary influence, used only for local scheduling."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class RankBoundaryInfluence:
    certainly_less:tuple
    possibly_less:tuple
    ambiguous:tuple
    weights:tuple
    influence:tuple

def rank_boundary_influence(lower,upper,threshold):
    lo=np.asarray(lower,dtype=np.float64);hi=np.asarray(upper,dtype=np.float64)
    if lo.ndim!=1 or hi.shape!=lo.shape or not 1<=len(lo)<=256 or not np.isfinite(lo).all()or not np.isfinite(hi).all()or np.any(lo>hi)or type(threshold)not in (int,float)or not np.isfinite(threshold)or int(threshold)!=threshold or threshold<1:
        raise ValueError('explicit bounded rank intervals and threshold')
    n=len(lo);k=int(threshold);others=~np.eye(n,dtype=bool)
    always=(hi[:,None]<lo[None,:])&others
    maybe=(lo[:,None]<hi[None,:])&others
    uncertain=maybe&~always
    a=always.sum(0);b=maybe.sum(0);amb=(a<k)&(b>=k)
    weights=np.zeros(n);weights[amb]=1/np.minimum(k-a[amb],b[amb]-k+1)
    # Row i affects ambiguous column j by uncertain strict comparison.
    # Own uncertain comparison count is the column total for candidate i.
    influence=uncertain.astype(np.float64)@weights+weights*uncertain.sum(0)
    return RankBoundaryInfluence(tuple(map(int,a)),tuple(map(int,b)),tuple(map(bool,amb)),tuple(map(float,weights)),tuple(map(float,influence)))
