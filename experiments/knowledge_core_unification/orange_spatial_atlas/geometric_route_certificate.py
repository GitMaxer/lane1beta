"""Conservative key-only uncertainty sets for a fitted median tree.

Given an externally supplied L2 error bound on the observed key, each
unit hyperplane can certify its side or keep both sides plausible. The
result is a superset of possible leaves, not source identity/authority.
"""
import numpy as np
from .adaptive_atlas_bands import MedianTree

def possible_leaves(tree,x,radius):
    if type(tree)is not MedianTree or type(radius)not in (float,int) or not np.isfinite(radius)or radius<0:raise ValueError("finite externally supplied error radius")
    a=np.asarray(x,float)
    if a.shape!=tree.nodes[0][0].shape or not np.isfinite(a).all():raise ValueError("matching finite key geometry")
    def sides(node):
        d,t,_,_=tree.nodes[node];m=float(a@d-t)
        # Equality is deliberately ambiguous. Small rounding guard prevents
        # numerical boundary from being advertised as a mathematical proof.
        b=float(radius*np.linalg.norm(d))+1e-12
        return (0,)if m < -b else (1,)if m > b else (0,1)
    if tree.leaves==2:return sides(0)
    return tuple(2*s+r for s in sides(0)for r in sides(1+s))
