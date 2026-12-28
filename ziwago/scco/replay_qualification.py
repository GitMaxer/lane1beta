"""Opt-in capture-only replay admission. Cue matching is not episode provenance.
Preview is read-only and uses the exact host clamping/rounding rule.
"""
import math
import torch
from ..core.synapse import _saturating_increment_

@torch.no_grad()
def plan_capture(syn, cue, factor, *, contact_mask=None):
    if cue.ndim != 1 or cue.numel() != syn.n_pre or not torch.isfinite(cue).all():
        raise ValueError('invalid replay cue')
    if not math.isfinite(float(factor)) or not 0 <= factor <= 1:
        raise ValueError('invalid capture fraction')
    if not bool(getattr(syn, 'learning_enabled', True)):
        hit = torch.zeros_like(syn.mask, dtype=torch.bool)
    else:
        hit = (syn.tag.ne(0) & cue.to(syn.tag.device).ne(0).unsqueeze(0)
               & syn._mutable_weight_mask())
    if contact_mask is not None:
        if contact_mask.dtype!=torch.bool or contact_mask.shape!=hit.shape:
            raise ValueError("Invalid physical contact mask")
        hit &= contact_mask.to(hit.device)
    slow = syn.w_slow[hit]
    fast = syn.w_fast[hit]
    portion = float(factor) * fast.clamp(*syn._fast_weight_bounds())
    new_slow = slow if factor == 0 else (slow + portion).clamp(*syn._slow_weight_bounds())
    actual = new_slow - slow
    if not torch.isfinite(actual).all() or not torch.isfinite(fast).all():
        raise ValueError('nonfinite capture weight')
    return hit, portion, new_slow, actual

@torch.no_grad()
def preview_capture(syn, cue, factor, *, contact_mask=None):
    hit, _, _, actual = plan_capture(syn, cue, factor, contact_mask=contact_mask)
    return int((actual != 0).sum()), float(actual.abs().sum())

@torch.no_grad()
def qualified_capture(syn, cue, factor, return_stats=True, *, tag_reserve=0.,contact_mask=None):
    # Experimental opt-in only: bounded reserve on actual moved contacts.
    # Default arithmetic and return schema remain the existing native path.
    if type(tag_reserve) not in (int,float) or not math.isfinite(tag_reserve) or not 0 <= tag_reserve <= .5:
        raise ValueError("Invalid qualified tag reserve")
    hit, portion, new_slow, actual = plan_capture(syn, cue, factor, contact_mask=contact_mask)
    moved = actual != 0
    indices = hit.nonzero(as_tuple=True)
    ix = tuple(v[moved] for v in indices)
    # Do not consume tags or clamp fast values when the actual slow change is zero.
    old_fast = syn.w_fast[ix].clone() if tag_reserve else None
    syn.w_slow[ix] = new_slow[moved]
    syn.w_fast[ix] = (syn.w_fast[ix] - actual[moved]).clamp(*syn._fast_weight_bounds())
    requested = portion[moved].abs()
    realized = (actual[moved].abs()
                / requested.clamp_min(torch.finfo(requested.dtype).tiny)).clamp(0.0, 1.0)
    rounding_tolerance = 4.0 * torch.finfo(requested.dtype).eps * requested
    realized = torch.where(
        requested - actual[moved].abs() <= rounding_tolerance,
        torch.ones_like(realized), realized)
    tag_stats = {}
    if tag_reserve:
        old_tag = syn.tag[ix].clone()
        remaining = syn.w_fast[ix]
        # Never preserve a tag for exhausted, inverted or increased fast
        # mass. The retained fraction scales with the actual fast remainder.
        ratio = (remaining.abs()/old_fast.abs().clamp_min(torch.finfo(old_fast.dtype).tiny)).clamp(0.,1.)
        ratio = torch.where((remaining*old_fast>0)&(remaining.abs()<old_fast.abs()),ratio,torch.zeros_like(ratio))
        normal = old_tag * (1.0-realized)
        kept = old_tag * (1.0-realized*(1.0-float(tag_reserve)*ratio))
        syn.tag[ix] = kept
        delta = (syn.tag[ix]-normal).abs()
        tag_stats = dict(reserved_contacts=int((delta>0).sum()),reserved_tag_l1=float(delta.sum()),
                         tag_before_l1=float(old_tag.abs().sum()),tag_after_l1=float(syn.tag[ix].abs().sum()))
    else:
        syn.tag[ix] = syn.tag[ix] * (1.0 - realized)
    if bool(getattr(syn, 'enable_scaffold', False)):
        syn.replay_captures[ix] = _saturating_increment_(syn.replay_captures[ix])
        syn.pnn_maturity[ix] = (syn.pnn_maturity[ix] + 0.14).clamp_(0.0, 1.0)
    count = int(moved.sum())
    return dict(matching_synapses=count, requested_transfer_l1=float(portion[moved].abs().sum()),
                applied_transfer_l1=float(actual[moved].abs().sum()), **tag_stats) if return_stats else count

@torch.no_grad()
def select_capture(columns, queue, factor):
    """Highest existing priority with nonzero predicted transfer. No queue edits.
    Reuse one dense readiness profile per column within this scan. This is safe
    because transfer is contact-local and cue matching is only a nonzero mask.
    Profiles are never cached across physical ticks. Predicted L1 uses a grouped
    float reduction; selection depends only on positive (nonnegative) mass.
    """
    order = sorted(range(len(queue)), key=lambda i: queue[i]['priority'], reverse=True)
    return _select_capture_ordered(columns, queue, factor, order)


def select_balanced_capture(columns, queue, factor, event_counts):
    """Opt-in event-fair order with the same native readiness preview."""
    from .replay_balance import balanced_order
    order, balance = balanced_order(queue, event_counts)
    index, stats = _select_capture_ordered(columns, queue, factor, order)
    return index, {**stats, **balance}


def select_resilient_capture(columns, queue, factor, event_counts, defer_event=None):
    """The same physical readiness preview, with one scan of retry cooldown."""
    from .replay_resilience import resilient_order
    order, resilience = resilient_order(queue, event_counts, defer_event)
    index, stats = _select_capture_ordered(columns, queue, factor, order)
    return index, {**stats, **resilience}


@torch.no_grad()
def _select_capture_ordered(columns, queue, factor, order):
    checked = visits = cells = cue_checks = 0
    profiles = {}
    for index in order:
        checked += 1
        total = 0.0
        for item in queue[index]['columns']:
            cid = item['id']; syn = columns[cid].w_ff; cue = item['pre']
            if cue.ndim != 1 or cue.numel() != syn.n_pre or not torch.isfinite(cue).all():
                raise ValueError('invalid replay cue')
            if cid not in profiles:
                visits += 1
                cells += syn.mask.numel()
                hit, _, _, actual = plan_capture(syn, torch.ones_like(cue), factor)
                mass = torch.zeros_like(syn.w_slow)
                mass[hit] = actual.abs()
                profiles[cid] = mass.sum(dim=0)
            cue_checks += 1
            total += float(profiles[cid][cue.to(syn.tag.device).ne(0)].sum())
        if total > 0:
            return index, dict(records_checked=checked, synapse_checks=visits, dense_cells=cells, cue_checks=cue_checks, predicted_l1=total)
    return None, dict(records_checked=checked, synapse_checks=visits, dense_cells=cells, cue_checks=cue_checks, predicted_l1=0.0)


@torch.no_grad()
def opportunity_profile(columns, queue, factor, *, contact_masks=None):
    """Read-only per-cue opportunity counts from the exact native pre-scan.

    Contacts can overlap across records: do not sum them as unique synapses.
    Compute each column once per scan; no state or clock is advanced.
    """
    profiles, rows = {}, []
    fields=("mutable","tagged","tagged_fast","saturated","positive","predicted_l1")
    if contact_masks is not None and len(contact_masks)!=len(queue):
        raise ValueError("Contact masks lack record provenance")
    for index,record in enumerate(queue):
        row=dict.fromkeys(fields,0)
        for item in record["columns"]:
            cid, cue=item["id"],item["pre"]
            syn=columns[cid].w_ff
            if cue.ndim!=1 or cue.numel()!=syn.n_pre or not torch.isfinite(cue).all():
                raise ValueError("invalid replay cue")
            if cid not in profiles:
                mutable=syn._mutable_weight_mask()
                if not bool(getattr(syn,"learning_enabled",True)):
                    mutable=torch.zeros_like(mutable)
                hit,portion,_,actual=plan_capture(syn,torch.ones_like(cue),factor)
                positive=torch.zeros_like(hit)
                positive[hit]=actual!=0
                saturated=torch.zeros_like(hit)
                slow=syn.w_slow[hit]
                lo,hi=syn._slow_weight_bounds()
                saturated[hit]=((portion>0)&(slow>=hi)|(portion<0)&(slow<=lo))&(actual==0)
                mass=torch.zeros_like(syn.w_slow)
                mass[hit]=actual.abs()
                matrices=(mutable,hit,hit&syn.w_fast.clamp(*syn._fast_weight_bounds()).ne(0),saturated,positive,mass)
                profiles[cid]=[m.sum(dim=0) for m in matrices] if contact_masks is None else matrices
            active=cue.to(syn.tag.device).ne(0)
            mask=None if contact_masks is None else contact_masks[index].get(cid)
            if contact_masks is not None:
                active=active.unsqueeze(0).expand_as(syn.mask)
                if mask is not None:
                    if mask.dtype!=torch.bool or mask.shape!=syn.mask.shape:
                        raise ValueError("Invalid profiled contact mask")
                    active=active & mask.to(active.device)
            for key,vec in zip(fields,profiles[cid],strict=True):
                value=vec[active].sum()
                row[key]+=float(value) if key=="predicted_l1" else int(value)
        row["status"]=("positive" if row["positive"] else "no_mutable_cue" if not row["mutable"]
                       else "no_tag" if not row["tagged"] else "no_fast" if not row["tagged_fast"]
                       else "saturated" if row["saturated"]==row["tagged_fast"]
                       else "no_representable_transfer")
        rows.append(row)
    return rows
