"""Read-only physical routing ledger: exposure → reachability → raw → final.

Consumes actual ZoneEventFrame sequences and a *frozen* zonal sparse map.
This is descriptive source accounting, not an effective-connectivity or
causal necessity estimator. No runtime edits; no learning or rewiring.
"""
from __future__ import annotations

import hashlib
import math
import numpy as np
import torch


def _array(value, name):
    if not isinstance(value, torch.Tensor):
        raise ValueError(f'{name} must be a captured tensor')
    # The accounting uses boolean events and explicit float64 mass, not native
    # logits. Converting bfloat16 via float32 is exact for its represented values.
    v = value.detach().cpu()
    if v.dtype == torch.bfloat16:
        v = v.float()
    return v.numpy()


def _ratio(a, b):
    return float(a / b) if b else None


def audit_mesh_delivery(frames, targets, weights, *, frozen_map_declared=False):
    """Audit one contiguous physical window from a caller-verified fixed mesh.

    Structural eligibility means a nonzero observed spike and positive mapped
    weight have a path to a destination, *before* qualification by gating,
    chemistry and competition. It is not a measurement of current amplitude.
    The final winner is authoritative; recurrent output is counted separately.
    A zero denominator is unavailable rather than a score of zero.
    """
    if frozen_map_declared is not True:
        raise ValueError('require a pinned map verified unchanged through capture')
    t = _array(targets, 'targets'); w = _array(weights, 'weights')
    if (t.ndim != 3 or t.shape != w.shape or any(n <= 0 for n in t.shape)
            or t.dtype.kind not in 'iu' or w.dtype.kind != 'f'
            or not np.isfinite(w).all() or np.any(w < 0)):
        raise ValueError('invalid frozen sparse topology')
    z, p, k = t.shape
    if np.any((t < 0) | (t >= p)) or z > 256 or p > 16384 or k > p:
        raise ValueError('invalid target IDs or bounded diagnostic geometry')
    positive = w > 0
    reachable_ever = np.zeros((z, p), dtype=bool)
    final_ever = np.zeros((z, p), dtype=bool)
    structural = np.stack([np.bincount(t[i][positive[i]], minlength=p) > 0 for i in range(z)])
    totals = np.zeros((z, 7), dtype=np.int64)
    mass = np.zeros(z, dtype=np.float64)
    first_tick = prev_tick = None
    frame_count = batch_size = 0
    recurrence = recurrence_with_raw = silence = fresh = total = 0
    zero_fresh_ticks = 0
    digest = hashlib.sha256()
    for arr in (t, w):
        digest.update(str(arr.dtype).encode()); digest.update(repr(arr.shape).encode()); digest.update(arr.tobytes())
    topology_sha = digest.hexdigest()
    for frame in frames:
        tid = getattr(frame, 'tick_id', None)
        if type(tid) is not int or tid < 0 or (prev_tick is not None and tid != prev_tick + 1):
            raise ValueError('nonconsecutive or invalid physical frame ID')
        active = tuple(frame.active_zone_ids)
        if (len(set(active)) != len(active) or any(type(i) is not int or not 0 <= i < z for i in active)):
            raise ValueError('invalid exposure identity')
        s = _array(frame.spikes_by_zone, 'spikes'); raw = _array(frame.mesh_winner_zones, 'raw winners')
        final = _array(frame.mesh_final_source, 'final sources'); a = _array(frame.mesh_activity, 'activity')
        if (s.ndim != 3 or s.shape[0] != z or s.shape[2] != p or not 0 < s.shape[1] <= 64
                or s.dtype.kind not in 'fbiu' or not np.isfinite(s).all() or np.any(s < 0)
                or raw.shape != s.shape[1:] or final.shape != raw.shape or a.shape != raw.shape
                or raw.dtype.kind not in 'iu' or final.dtype.kind not in 'iu' or a.dtype.kind != 'f'
                or not np.isfinite(a).all() or np.any(a < 0)
                or np.any((raw < -1) | (raw >= z)) or np.any((final < -2) | (final >= z))):
            raise ValueError('malformed physical mesh evidence')
        if frame_count and s.shape[1] != batch_size:
            raise ValueError('batch geometry changed within physical window')
        exposed = np.zeros(z,dtype=bool); exposed[list(active)] = True
        if np.any(s[~exposed] != 0) or not np.all(exposed[raw[raw>=0]]):
            raise ValueError('activity or proposal assigned to non-exposed zone')
        if (np.any((final >= 0) & (final != raw)) or np.any((final == -1) & (raw != -1))
                or np.any((a > 0) != (final != -1))):
            raise ValueError('raw/final/activity physical conservation mismatch')
        batch_size = s.shape[1]
        for i in active:
            totals[i,0] += 1
            totals[i,1] += int(np.any(s[i] > 0))
            totals[i,2] += int(np.count_nonzero(s[i] > 0))
            for b in range(batch_size):
                live = s[i,b] > 0
                reachable = np.zeros(p,dtype=bool)
                edges = t[i, live][positive[i,live]]
                reachable[edges] = True
                r = raw[b] == i; f = final[b] == i
                if np.any(r & ~reachable):
                    raise ValueError('observed raw proposal lacks structural path from a captured event')
                totals[i,3] += int(reachable.sum())
                totals[i,4] += int(r.sum())
                totals[i,5] += int(f.sum())
                totals[i,6] += int((r & (final[b] == -2)).sum())
                reachable_ever[i] |= reachable; final_ever[i] |= f
                mass[i] += float(a[b,f].sum(dtype=np.float64))
        rmask = final == -2
        recurrence += int(rmask.sum()); recurrence_with_raw += int((rmask & (raw>=0)).sum())
        silence += int((final==-1).sum()); fresh += int((final>=0).sum()); total += final.size
        zero_fresh_ticks += int(not np.any(final>=0))
        if first_tick is None: first_tick = tid
        prev_tick = tid; frame_count += 1
        if frame_count > 4096:
            raise ValueError('exceeds bounded offline diagnostic window')
    if not frame_count:
        raise ValueError('no physical frames')
    if (fresh + recurrence + silence != total or int(totals[:,5].sum()) != fresh
            or int(totals[:,6].sum()) != recurrence_with_raw
            or np.any(totals[:,4] != totals[:,5]+totals[:,6])
            or not np.isfinite(mass).all()):
        raise RuntimeError('source ledger failed accounting')
    rows = []
    for i, (exposure, spiking, spike_cells, paths, raw_wins, final_wins, vetoes) in enumerate(totals.tolist()):
        rows.append(dict(zone=i, exposed_ticks=exposure, spiking_ticks=spiking,
            observed_spike_cells=spike_cells, structural_destinations=int(structural[i].sum()),
            event_reachable_destination_count=paths, event_reachable_distinct_destinations=int(reachable_ever[i].sum()),
            raw_wins=raw_wins, final_wins=final_wins, recurrent_vetoes=vetoes,
            final_distinct_destinations=int(final_ever[i].sum()), final_output_mass=float(mass[i]),
            raw_win_per_reachable=_ratio(raw_wins,paths), final_win_per_raw=_ratio(final_wins,raw_wins),
            recurrent_veto_per_raw=_ratio(vetoes,raw_wins)))
    shares = totals[:,5].astype(float) / fresh if fresh else np.zeros(z)
    q = shares[shares>0]
    return dict(schema='mesh_delivery_audit.v1', first_tick=first_tick,last_tick=prev_tick,ticks=frame_count,
                frozen_topology_sha256=topology_sha, batch_size=batch_size,destinations_per_batch=p,
                count_total=total, final_fresh=fresh, final_recurrent=recurrence,final_silent=silence,
                recurrent_over_raw=recurrence_with_raw,recurrent_without_raw=recurrence-recurrence_with_raw,
                ticks_without_final_fresh=zero_fresh_ticks, effective_fresh_zone_count=float(math.exp(-float(np.dot(q,np.log(q))))) if fresh else None,
                zones=rows, observed_source_accounting_only=True, causal_necessity_proven=False,
                topology_change_authorized=False)
