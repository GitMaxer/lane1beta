"""Read/write wrapper for existing tagged capture, opt-in diagnostics only.

No new credit rule, cue matching or learning. Immediate weight conservation is
checked separately from the downstream dynamics. Float32 rounding is measured.
"""
import math
import torch

@torch.no_grad()
def audited_capture(syn, cue, factor, *, capture_fn=None):
    if cue.ndim != 1 or cue.numel() != syn.n_pre or not torch.isfinite(cue).all():
        raise ValueError('invalid replay cue')
    if not math.isfinite(float(factor)) or not 0 <= factor <= 1:
        raise ValueError('invalid capture fraction')
    slow=syn.w_slow.clone();fast=syn.w_fast.clone();tags=syn.tag.clone()
    hit=(tags != 0) & cue.to(tags.device).ne(0).unsqueeze(0) & syn.mask
    stats=(syn.consolidate_tagged(cue,factor=factor,return_stats=True) if capture_fn is None
           else capture_fn(syn,cue,factor,return_stats=True))
    ds=syn.w_slow-slow;df=syn.w_fast-fast
    consumed=(tags!=0)&(syn.tag==0)
    transferred=ds!=0
    error=(syn.w_slow+syn.w_fast)-(slow+fast)
    audit=dict(eligible_tags=int(hit.sum()),consumed_tags=int(consumed.sum()),
               transferred_synapses=int(transferred.sum()),
               consumed_without_transfer=int((consumed&~transferred).sum()),
               actual_slow_l1=float(ds.abs().sum()),actual_fast_l1=float(df.abs().sum()),
               sum_error_l1=float(error.abs().sum()),sum_error_max=float(error.abs().max()),
               changes_outside_cue=int(((transferred|(df!=0)|consumed)&~hit).sum()))
    return stats,audit
