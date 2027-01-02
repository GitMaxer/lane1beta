"""Finite-sample grouped split-conformal candidate sets (detached GOA).

A group is an independently sampled participant/source, not a row or repeated
window. Exchangeability applies to group-level scores, not arbitrary future
contexts. Held combinations may violate this assumption; report their coverage
rather than invoke a distribution-free guarantee for them.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class GroupThreshold:
    alpha: float
    groups: int
    rank: int
    value: float

    @property
    def informative(self):
        return math.isfinite(self.value)


def calibrate_group_max(scores, groups, alpha):
    """Use a group's worst nonconformity; rank ceil((n+1)*(1-alpha))."""
    s=np.asarray(scores,dtype=np.float64)
    g=tuple(groups)
    if s.ndim!=1 or len(g)!=len(s) or not len(g) or not np.isfinite(s).all() or not 0<alpha<1:
        raise ValueError('invalid calibration')
    maxima={}
    for score,group in zip(s,g):
        if not isinstance(group,(str,int)) or isinstance(group,bool): raise ValueError('group identity')
        maxima[group]=max(float(score),maxima.get(group,-math.inf))
    n=len(maxima)
    k=math.ceil((n+1)*(1-alpha))
    val=sorted(maxima.values())[k-1] if k<=n else math.inf
    return GroupThreshold(alpha,n,k,val)


def candidate_set(scores, threshold):
    a=np.asarray(scores,dtype=np.float64)
    if a.ndim<2 or not a.shape[-1] or not np.isfinite(a).all() or not isinstance(threshold,GroupThreshold):
        raise ValueError('invalid candidate scores/threshold')
    return a<=threshold.value


def singleton_roles(mask, identities):
    """Return identities only when each role has exactly one candidate.

    This is epistemic abstention, not a verified fact or decoder answer.
    """
    m=np.asarray(mask)
    i=np.asarray(identities)
    if m.dtype!=np.bool_ or m.ndim<2 or i.ndim!=1 or m.shape[-1]!=len(i) or len(set(i.tolist()))!=len(i):
        raise ValueError('invalid role masks')
    singleton=(m.sum(-1)==1).all(-1)
    values=i[m.argmax(-1)]
    return values,singleton
