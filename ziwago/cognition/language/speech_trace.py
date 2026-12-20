"""Presynaptic evidence on the same physical ticks as final Mesh events."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def grounded_zone_trace(frames, *, n_zones: int, width: int, bins: int):
    """Pool FF × final zonal activity across time for single-utterance SLL.

    A sample records co-occurrence, not a derivative or a token score.
    Recurrence (-2) and silence (-1) have no new cortical transmitter.
    """
    if any(type(n) is not int or n < 1 for n in (n_zones, width, bins)):
        raise ValueError("Positive trace dimensions required")
    if not frames:
        return torch.zeros(bins, n_zones, width)
    previous = None
    samples = []
    for frame in frames:
        tick = getattr(frame, "tick_id", None)
        if type(tick) is not int or (previous is not None and tick <= previous):
            raise ValueError("Trace requires strictly increasing physical tick IDs")
        previous = tick
        a = getattr(frame, "mesh_activity", None)
        source = getattr(frame, "mesh_final_source", None)
        ff = getattr(frame, "zone_afferents", None)
        if not all(isinstance(t, torch.Tensor) for t in (a, source, ff)):
            raise ValueError("Missing Mesh or afferent tensor field in event frame")
        if (a.ndim != 2 or a.shape[0] != 1 or a.shape[1] == 0 or a.shape != source.shape
                or ff.shape != (n_zones, 1, width)):
            raise ValueError("Wrong single-query frame shape or afferent width")
        if (source.dtype not in (torch.int32, torch.int64) or
                (source < -2).any() or (source >= n_zones).any()):
            raise ValueError("Invalid final source ID")
        if a.device != ff.device or a.device != source.device:
            raise ValueError("Inconsistent device in speech frame")
        if not torch.isfinite(ff).all() or not torch.isfinite(a).all() or (a < 0).any():
            raise ValueError("Expected finite afferents and finite nonnegative activity")
        mass = a.new_zeros(n_zones)
        mass.scatter_add_(0, source[0].long().clamp_min(0), a[0] * (source[0] >= 0))
        samples.append(mass[:, None] * ff[:, 0, :])
    trace = torch.stack(samples)
    return F.adaptive_avg_pool1d(trace.movedim(0, -1), bins).movedim(-1, 0).contiguous()


@torch.no_grad()
def source_clock_binding(frames, encoder, temporal):
    """Project final zone × address × afferent coincidences onto two time traces.

    Called after grounded_zone_trace and same-tick validation. Each event
    uses only its own zone's FF. Identical event packets received at two
    different latencies retain different instant / elapsed fractions. The
    clock is relative to physical onset, including silent recovery ticks.
    No output at all is created from recurrence-only or silent activity.
    """
    if not frames:
        raise ValueError("Missing physical onset")
    width = temporal.shape[1] // 2
    if temporal.shape[1] != 128 or encoder.shape[1] != temporal.shape[0]:
        raise ValueError("Expected the existing E and T bases of compact SLL")
    origin = int(frames[0].tick_id)
    total = temporal.new_zeros(2, width)
    for frame in frames:
        sources = frame.mesh_final_source[0]
        active = (sources >= 0).nonzero().flatten()
        if not active.numel():
            continue
        # Select E rows only for real winners. Reuse an independent cyclic
        # assignment of those basis rows to the 64 afferents of each zone.
        zones = sources[active].long()
        ff = frame.zone_afferents[:, 0].to(encoder)
        basis_ids = torch.arange(ff.numel(), device=encoder.device).reshape(ff.shape)
        basis = encoder[basis_ids % encoder.shape[0]]
        pre = (ff.unsqueeze(-1) * basis).sum(1)
        mass = frame.mesh_activity[0, active].to(encoder)
        bound = (mass[:, None] * encoder[active] * pre[zones]).sum(0)
        code = bound @ temporal[:, :width]
        elapsed = int(frame.tick_id) - origin
        instant = 1.0 / (1 + elapsed)
        total[0].add_(code, alpha=instant)
        total[1].add_(code, alpha=1.0 - instant)
    return F.normalize(total.flatten(), dim=0)
