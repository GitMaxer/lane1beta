"""Research-only lossless packed resource rebinding from actual native edge-reset receipts."""
from __future__ import annotations
import torch
from .resource_column_archive import digest

def rebind_after_resets(state,old_mask,new_mask,reset_indices):
    """Reset declared native coordinates to 1 without materializing dense u.

    The receipt must be captured at native _reset_edge_state, not inferred
    from final-mask diff: remove+rebirth at the same coordinate can leave
    the final mask unchanged while still resetting the resource.
    """
    state.validate(old_mask)
    if new_mask.shape!=state.shape or new_mask.dtype!=torch.bool or reset_indices.ndim!=1 or reset_indices.dtype!=torch.int64 or not len(reset_indices) or int(reset_indices.min())<0 or int(reset_indices.max())>=old_mask.numel():raise ValueError("invalid native edge reset receipt")
    ix=torch.unique(reset_indices,sorted=True);changed=(old_mask!=new_mask).flatten().nonzero().flatten()
    if len(changed) and not torch.isin(changed,ix).all():raise ValueError("unreceipted native topology change")
    keep=~torch.isin(state.indices,ix);kept_ix=state.indices[keep];kept_v=state.values[keep]
    cols=ix%state.shape[1];representative=torch.where(new_mask.flatten()[ix],state.active[cols],state.inactive[cols])
    needs=representative.view(torch.int32)!=torch.ones_like(representative).view(torch.int32)
    new_ix=torch.cat((kept_ix,ix[needs]));new_v=torch.cat((kept_v,torch.ones(int(needs.sum()),dtype=torch.float32)))
    order=new_ix.argsort();state.indices=new_ix[order];state.values=new_v[order];state.mask_sha=digest(new_mask)
    return dict(reset_events=len(reset_indices),unique_reset_edges=len(ix),changed_edges=len(changed),same_final_reset_edges=len(ix)-len(changed),exceptions=len(state.indices))
