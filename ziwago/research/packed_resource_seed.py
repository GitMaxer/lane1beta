"""Research-only direct exact seed: column maxima with explicit exceptions.

No serialized intermediate. This is not a modal encoder; reject a seed if its
in-memory representation exceeds the specified dense budget.
"""
import math
import torch
from .packed_resource_state import PackedResourceState
from .resource_column_archive import digest

@torch.no_grad()
def direct_seed(u,mask,*,max_fraction=.5):
    if (u.ndim!=2 or not u.numel() or u.shape!=mask.shape or u.dtype!=torch.float32 or mask.dtype!=torch.bool
        or u.device.type!="cpu" or mask.device.type!="cpu" or not math.isfinite(max_fraction) or not 0<max_fraction<=1
        or not bool(torch.isfinite(u).all() and (u>0).all() and (u<=1).all())):raise ValueError("invalid native direct resource seed")
    active=torch.where(mask,u,0.).amax(0);inactive=torch.where(~mask,u,0.).amax(0)
    active.masked_fill_(active==0,1.);inactive.masked_fill_(inactive==0,1.)
    base=torch.where(mask,active[None,:],inactive[None,:]);ix=(u.view(torch.int32)!=base.view(torch.int32)).flatten().nonzero().flatten()
    if 8*u.shape[1]+12*ix.numel()>max_fraction*u.numel()*4:raise ValueError("direct compact seed exceeds budget")
    state=PackedResourceState.__new__(PackedResourceState);state.active=active;state.inactive=inactive;state.indices=ix;state.values=u.flatten()[ix]
    state.shape=tuple(u.shape);state.mask_sha=digest(mask)
    return state
