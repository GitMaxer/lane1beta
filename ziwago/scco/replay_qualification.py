"""Opt-in capture-only replay admission. Cue matching is not episode provenance.
Preview is read-only and uses the exact host clamping/rounding rule.
"""
import math
import torch
from ..core.synapse import _saturating_increment_

@torch.no_grad()
def plan_capture(syn, cue, factor):
    if cue.ndim != 1 or cue.numel() != syn.n_pre or not torch.isfinite(cue).all():
        raise ValueError('invalid replay cue')
    if not math.isfinite(float(factor)) or not 0 <= factor <= 1:
        raise ValueError('invalid capture fraction')
    if not bool(getattr(syn, 'learning_enabled', True)):
        hit = torch.zeros_like(syn.mask, dtype=torch.bool)
    else:
        hit = (syn.tag.ne(0) & cue.to(syn.tag.device).ne(0).unsqueeze(0)
               & syn._mutable_weight_mask())
    slow = syn.w_slow[hit]
    fast = syn.w_fast[hit]
    portion = float(factor) * fast.clamp(*syn._fast_weight_bounds())
    new_slow = slow if factor == 0 else (slow + portion).clamp(*syn._slow_weight_bounds())
    actual = new_slow - slow
    if not torch.isfinite(actual).all() or not torch.isfinite(fast).all():
        raise ValueError('nonfinite capture weight')
    return hit, portion, new_slow, actual

@torch.no_grad()
def preview_capture(syn, cue, factor):
    hit, _, _, actual = plan_capture(syn, cue, factor)
    return int((actual != 0).sum()), float(actual.abs().sum())

@torch.no_grad()
def qualified_capture(syn, cue, factor, return_stats=True):
    hit, portion, new_slow, actual = plan_capture(syn, cue, factor)
    moved = actual != 0
    indices = hit.nonzero(as_tuple=True)
    ix = tuple(v[moved] for v in indices)
    # Do not consume tags or clamp fast values when the actual slow change is zero.
    syn.w_slow[ix] = new_slow[moved]
    syn.w_fast[ix] = (syn.w_fast[ix] - actual[moved]).clamp(*syn._fast_weight_bounds())
    requested = portion[moved].abs()
    realized = (actual[moved].abs()
                / requested.clamp_min(torch.finfo(requested.dtype).tiny)).clamp(0.0, 1.0)
    rounding_tolerance = 4.0 * torch.finfo(requested.dtype).eps * requested
    realized = torch.where(
        requested - actual[moved].abs() <= rounding_tolerance,
        torch.ones_like(realized), realized)
    syn.tag[ix] = syn.tag[ix] * (1.0 - realized)
    if bool(getattr(syn, 'enable_scaffold', False)):
        syn.replay_captures[ix] = _saturating_increment_(syn.replay_captures[ix])
        syn.pnn_maturity[ix] = (syn.pnn_maturity[ix] + 0.14).clamp_(0.0, 1.0)
    count = int(moved.sum())
    return dict(matching_synapses=count, requested_transfer_l1=float(portion[moved].abs().sum()),
                applied_transfer_l1=float(actual[moved].abs().sum())) if return_stats else count

@torch.no_grad()
def select_capture(columns, queue, factor, *, fragile=False):
    """Highest existing priority with nonzero predicted transfer. No queue edits.
    Reuse one dense readiness profile per column within this scan. This is safe
    because transfer is contact-local and cue matching is only a nonzero mask.
    Profiles are never cached across physical ticks. Predicted L1 uses a grouped
    float reduction; selection depends only on positive (nonnegative) mass.
    """
    if type(fragile) is not bool:
        raise ValueError("fragile must be a bool")
    if fragile:
        return _select_fragile_capture(columns, queue, factor)
    checked = visits = cells = cue_checks = 0
    profiles = {}
    for index in sorted(range(len(queue)), key=lambda i: queue[i]['priority'], reverse=True):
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

def _select_fragile_capture(columns, queue, factor):
    """Risk proxy on transferable contacts, not measured forgetting.

    Build one read-only profile per column, batch all cues for that column,
    and transfer only the reduced masses to the host. No per-cue GPU sync.
    """
    grouped = {}
    totals = [[0.0, 0.0] for _ in queue]
    for index, record in enumerate(queue):
        priority = record["priority"]
        if (type(priority) not in (int, float) or not math.isfinite(priority) or priority < 0):
            raise ValueError("invalid fragile replay priority")
        seen = set()
        for row in record["columns"]:
            cid, cue = row["id"], row["pre"]
            if type(cid) is not int or not 0 <= cid < len(columns) or cid in seen:
                raise ValueError("invalid replay column")
            seen.add(cid)
            if (not isinstance(cue, torch.Tensor) or not cue.is_floating_point()
                    or cue.shape != (columns[cid].w_ff.n_pre,)):
                raise ValueError("invalid replay cue")
            grouped.setdefault(cid, []).append((index, cue))

    cells = checks = 0
    for cid, entries in grouped.items():
        syn = columns[cid].w_ff
        cells += syn.mask.numel()
        checks += len(entries)
        cues = torch.stack([x.to(syn.tag.device) for _, x in entries])
        if not bool(torch.isfinite(cues).all()):
            raise ValueError("invalid replay cue")
        hit, _, _, actual = plan_capture(syn, torch.ones_like(cues[0]), factor)
        fast, slow = syn.w_fast[hit].abs().double(), syn.w_slow[hit].abs().double()
        share = fast / (fast + slow).clamp_min(torch.finfo(fast.dtype).tiny)
        # Reuse a single temporary. Accumulate in double so small but
        # representable slow changes survive the profile and cue reductions.
        mass = torch.zeros_like(syn.w_slow, dtype=torch.float64)
        mass[hit] = actual.abs().double()
        ready = mass.sum(dim=0)
        mass[hit] = actual.abs().double() * share
        profile = torch.stack((ready, mass.sum(dim=0)))
        amount = (profile[None] * cues.ne(0)[:, None]).sum(dim=-1).tolist()
        for (index, _), (total, risk_mass) in zip(entries, amount):
            totals[index][0] += total
            totals[index][1] += risk_mass

    best, mass, risk, key = None, 0.0, 0.0, None
    for index, (total, risk_mass) in enumerate(totals):
        if not all(math.isfinite(v) and v >= 0 for v in (total, risk_mass)):
            raise ValueError("invalid fragile replay profile")
        if total > 0:
            fraction = min(1.0, risk_mass / total)
            priority = queue[index]["priority"]
            # Equivalent to priority * (1 + fraction/2), scaled to avoid
            # overflow. Stable ties favor the original priority/order.
            rank = (priority * ((2.0 + fraction) / 3.0), priority)
            if key is None or rank > key:
                key, best, mass, risk = rank, index, total, fraction
    return best, dict(records_checked=len(queue), synapse_checks=len(grouped),
                      dense_cells=cells, cue_checks=checks, predicted_l1=mass,
                      fragility_sum=risk, fragile_selections=int(best is not None))
