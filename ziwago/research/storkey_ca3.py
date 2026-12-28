"""Research-only incremental Storkey local-field CA3 candidate."""
from __future__ import annotations
import torch

@torch.no_grad()
def storkey_update(w,xi,*,decay=1.,strength=1.):
    if (w.ndim!=2 or w.shape[0]!=w.shape[1] or xi.shape!=(len(w),)
        or w.dtype!=torch.float32 or xi.dtype!=torch.float32 or w.device.type!="cpu" or xi.device.type!="cpu"
        or not bool(torch.isfinite(w).all()) or not bool(((xi==1)|(xi==-1)).all())
        or not bool(torch.equal(w,w.T)) or bool(w.diag().count_nonzero()) or not bool((w.abs()<=1).all())
        or not 0<decay<=1 or not 0<=strength<=1):
        raise ValueError("finite symmetric native autoassociation required")
    base=w*decay;field=base@xi
    # h_ij = (W xi)_i - W_ij xi_j (diagonal zero).
    # Corrections derive from frozen OLD local fields, no pattern archive.
    dw=(torch.outer(xi,xi)-strength*(torch.outer(xi,field)+torch.outer(field,xi)-2*base))/len(w)
    # Symmetric sum and exact native diagonal/box contract.
    out=(base+dw).clamp(-1.,1.);out.fill_diagonal_(0.)
    if not torch.equal(out,out.T) or not bool(torch.isfinite(out).all()):raise ValueError("candidate failed symmetry or finite contract")
    return out
