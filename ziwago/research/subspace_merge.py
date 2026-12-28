"""Research-only merge of disjoint authenticated ridge sufficient statistics.

Uses a union basis and transformed Gram/cross contributions. Coordinate
compatibility does not establish physiology compatibility: use same bound
owner acquisition in the controlled caller, no cross-organism promotion.
"""
from __future__ import annotations
import torch
from .subspace_revision import SubspaceRevision
from .native_continual import feature_coordinates

@torch.no_grad()
def merge(loop,left,right,*,left_sha256,right_sha256):
    if (type(left) is not SubspaceRevision or type(right) is not SubspaceRevision
            or left.sha256()!=left_sha256 or right.sha256()!=right_sha256 or left.coordinates!=right.coordinates
            or left.coordinates!=feature_coordinates(loop) or left.used&right.used or left.basis.used&right.basis.used):
        raise ValueError("unbound or overlapping sufficient statistics")
    a,b=left.basis,right.basis
    if (a.ids!=b.ids or a.width!=b.width or a.ridge!=b.ridge or a.tol!=b.tol or not a.observations or not b.observations):
        raise ValueError("incompatible solver statistics")
    result=SubspaceRevision(loop,ridge=a.ridge);c=result.basis;c.tol=a.tol
    # Stable deterministic twice-orthogonalized union in supplied shard order.
    q=a.q.clone()
    for col in b.q.T:
        r=col-q@(q.T@col);r-=q@(q.T@r);n=float(r.norm())
        if n>c.tol:
            if q.shape[1]>=a.width:raise RuntimeError("union basis overflow")
            q=torch.cat((q,(r/n)[:,None]),dim=1)
    c.q=q;pa=q.T@a.q;pb=q.T@b.q
    err=max(float((a.q-q@pa).abs().max()),float((b.q-q@pb).abs().max()))
    if err>1e-8:raise ValueError("union basis lost support")
    g=pa@a.gram@pa.T+pb@b.gram@pb.T;c.gram=(g+g.T)*.5
    for t in sorted(set(a.cross)|set(b.cross)):
        ca=pa@a.cross[t] if t in a.cross else torch.zeros(q.shape[1],dtype=torch.float64)
        cb=pb@b.cross[t] if t in b.cross else torch.zeros(q.shape[1],dtype=torch.float64)
        c.cross[t]=ca+cb;c.counts[t]=a.counts.get(t,0)+b.counts.get(t,0)
    c.observations=a.observations+b.observations;c.used=a.used|b.used;c.discarded_max=max(a.discarded_max,b.discarded_max);c.discarded_sq=a.discarded_sq+b.discarded_sq
    result.active=left.active|right.active;result.used=left.used|right.used
    return result,dict(left_rank=a.q.shape[1],right_rank=b.q.shape[1],union_rank=q.shape[1],max_subspace_residual=err)
