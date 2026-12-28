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

def rebase_modal(state,mask):
    """Choose modal base per active/inactive column from compact factors only."""
    state.validate(mask);r,c=state.shape;before=len(state.indices);old_ix=state.indices;old_v=state.values
    out_ix=[];out_v=[];active=state.active.clone();inactive=state.inactive.clone()
    for col in range(c):
        selected=(old_ix%c)==col
        if not bool(selected.any()):continue
        ix=old_ix[selected];v=old_v[selected];rr=ix//c
        for flag,base in ((True,active),(False,inactive)):
            where=mask[rr,col]==flag;ei=ix[where];ev=v[where]
            if not len(ei):continue
            members=(mask[:,col]==flag).nonzero().flatten()
            base_rows=members[~torch.isin(members,ei//c)]
            values,counts=torch.unique(torch.cat((ev.view(torch.int32),base[col:col+1].view(torch.int32))),return_counts=True,sorted=True)
            basebit=base[col:col+1].view(torch.int32)[0];counts[values==basebit]+=len(base_rows)-1
            modal=values[counts.argmax()].view(torch.float32)
            if modal.view(torch.int32)!=basebit and len(base_rows):
                out_ix.append(base_rows*c+col);out_v.append(base[col].expand(len(base_rows)).clone())
            keep=ev.view(torch.int32)!=modal.view(torch.int32)
            out_ix.append(ei[keep]);out_v.append(ev[keep]);base[col]=modal
    if out_ix:
        ix=torch.cat(out_ix);v=torch.cat(out_v);order=ix.argsort();ix=ix[order];v=v[order]
    else:ix=torch.empty(0,dtype=torch.int64);v=torch.empty(0,dtype=torch.float32)
    if len(ix)>before:raise RuntimeError("modal rebase increased exception count")
    state.active=active;state.inactive=inactive;state.indices=ix;state.values=v
    return dict(exceptions_before=before,exceptions_after=len(ix))
