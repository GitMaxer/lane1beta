"""Presynaptic evidence on the same physical ticks as final Mesh events."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from ziwago.cortex.moe_cortex import ZoneEventFrame


def _dense_real(value):
    return (torch.is_tensor(value) and value.layout == torch.strided
            and not value.is_complex() and not value.is_quantized)


def _validate_native_metadata(frame, activity, source, afferents, n_zones):
    """Check real physical receipt metadata, not legacy synthetic probe rows.

    This is admission, not a reconstruction of omitted physical ticks or a
    sparse destination-support certificate (the latter stays external).
    """
    spikes, weights = frame.spikes_by_zone, frame.zone_weights
    population = activity.shape[1]
    ids = frame.active_zone_ids
    if (type(ids) is not tuple or any(type(i) is not int or not 0 <= i < n_zones for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid native speech active-zone identities")
    if (not activity.is_floating_point() or not afferents.is_floating_point()
            or not _dense_real(spikes) or spikes.shape != (n_zones, 1, population)
            or not _dense_real(weights) or weights.shape != (n_zones,)
            or spikes.device != source.device or weights.device != source.device):
        raise ValueError("Invalid native speech raster/route geometry or device")
    if frame.chemistry is not None and (type(frame.chemistry.tick_id) is not int
            or frame.chemistry.tick_id != frame.tick_id):
        raise ValueError("Native speech chemistry and event clocks differ")
    active = torch.zeros(n_zones, dtype=torch.bool, device=source.device)
    if ids:
        active[list(ids)] = True
    selected = source[0] >= 0
    winner_ids = source[0].clamp_min(0).long()  # caller already checked range
    owner_support = active & (weights > 0) & (spikes[:, 0] > 0).any(1)
    valid = (((spikes == 0) | (spikes == 1)).all()
             & torch.isfinite(weights).all() & (weights >= 0).all()
             & ((~active)[:, None, None] * spikes == 0).all()
             & ((~active)[:, None, None] * afferents == 0).all()
             & ((activity > 0) == (source != -1)).all()
             & (activity <= 2).all()
             & ((~selected) | owner_support[winner_ids]).all())
    proposal = frame.mesh_winner_zones
    if proposal is not None:
        if (not _dense_real(proposal) or proposal.shape != source.shape
                or proposal.dtype not in (torch.int32, torch.int64) or proposal.device != source.device):
            raise ValueError("Invalid raw native zonal winner proposal")
        valid = (valid & ((proposal >= -1) & (proposal < n_zones)).all()
                 & ((~selected) | (proposal[0] == source[0])).all())
    if not bool(valid):
        raise ValueError("Native speech activity, source, same-tick raster or route mismatch")


@torch.no_grad()
def _grounded_zone_trace_reference(frames, *, n_zones: int, width: int, bins: int,
                                   expected_population: int | None = None):
    """Pool FF × final zonal activity across time for single-utterance SLL.

    A sample records co-occurrence, not a derivative or a token score.
    Recurrence (-2) and silence (-1) have no new cortical transmitter.
    """
    if (any(type(n) is not int or n < 1 for n in (n_zones, width, bins))
            or (expected_population is not None and
                (type(expected_population) is not int or expected_population < 1))):
        raise ValueError("Positive trace dimensions required")
    if not frames:
        return torch.zeros(bins, n_zones, width)
    previous = None
    samples = []
    for frame in frames:
        tick = getattr(frame, "tick_id", None)
        if type(tick) is not int or tick < 0 or (previous is not None and tick <= previous):
            raise ValueError("Trace requires strictly increasing physical tick IDs")
        previous = tick
        a = getattr(frame, "mesh_activity", None)
        source = getattr(frame, "mesh_final_source", None)
        ff = getattr(frame, "zone_afferents", None)
        if not all(_dense_real(t) for t in (a, source, ff)):
            raise ValueError("Missing or invalid real Mesh or afferent tensor field in event frame")
        if (a.ndim != 2 or a.shape[0] != 1 or a.shape[1] == 0 or a.shape != source.shape
                or ff.shape != (n_zones, 1, width)
                or (expected_population is not None and a.shape[1] != expected_population)):
            raise ValueError("Wrong single-query frame shape or afferent width")
        if (source.dtype not in (torch.int32, torch.int64) or
                (source < -2).any() or (source >= n_zones).any()):
            raise ValueError("Invalid final source ID")
        if a.device != ff.device or a.device != source.device:
            raise ValueError("Inconsistent device in speech frame")
        if not torch.isfinite(ff).all() or not torch.isfinite(a).all() or (a < 0).any():
            raise ValueError("Expected finite afferents and finite nonnegative activity")
        if isinstance(frame, ZoneEventFrame):
            _validate_native_metadata(frame, a, source, ff, n_zones)
        mass = a.new_zeros(n_zones)
        mass.scatter_add_(0, source[0].long().clamp_min(0), a[0] * (source[0] >= 0))
        samples.append(mass[:, None] * ff[:, 0, :])
    trace = torch.stack(samples)
    pooled = F.adaptive_avg_pool1d(trace.movedim(0, -1), bins).movedim(-1, 0).contiguous()
    if not bool(torch.isfinite(pooled).all()):
        raise ValueError("Nonfinite grounded speech pooling result")
    return pooled


def _native_fast_chunk(frames, n_zones, width, expected_population, previous):
    """Validate homogeneous concrete native receipts in one host decision.

    Return None on *any* structural/semantic anomaly. The reference then
    enforces the original sequential validation/error ordering. Bounds are
    checked explicitly; gather is clamped only to keep a bad receipt from
    causing a device-side index error before the reference rejects it.
    """
    arrays = []
    active = []
    signature = None
    floats = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
    for frame in frames:
        if type(frame) is not ZoneEventFrame:
            return None
        tick, ids = frame.tick_id, frame.active_zone_ids
        if (type(tick) is not int or tick < 0 or (previous is not None and tick <= previous)
                or type(ids) is not tuple or any(type(i) is not int or not 0 <= i < n_zones for i in ids)
                or len(set(ids)) != len(ids)):
            return None
        previous = tick
        if frame.chemistry is not None and (type(frame.chemistry.tick_id) is not int
                or frame.chemistry.tick_id != tick):
            return None
        a, source, ff, spikes, weights, proposal = (
            frame.mesh_activity, frame.mesh_final_source, frame.zone_afferents,
            frame.spikes_by_zone, frame.zone_weights, frame.mesh_winner_zones)
        values = (a, source, ff, spikes, weights) + (() if proposal is None else (proposal,))
        if any(type(t) is not torch.Tensor or not _dense_real(t) for t in values):
            return None
        if (a.ndim != 2 or a.shape[0] != 1 or a.shape[1] == 0 or source.shape != a.shape
                or (expected_population is not None and a.shape[1] != expected_population)
                or ff.shape != (n_zones, 1, width) or spikes.shape != (n_zones, 1, a.shape[1])
                or weights.shape != (n_zones,) or source.dtype not in (torch.int32, torch.int64)
                or any(t.dtype not in floats for t in (a, ff, spikes, weights))
                or a.device.type not in ("cpu", "cuda") or any(t.device != a.device for t in values)
                or (proposal is not None and (proposal.shape != source.shape or
                    proposal.dtype not in (torch.int32, torch.int64)))):
            return None
        sig = tuple((t.shape, t.dtype, t.device) for t in values)
        if signature is not None and sig != signature:
            return None
        signature = sig
        arrays.append(values)
        active.append([i in ids for i in range(n_zones)])

    # Native geometry is normally small. Do not pack arbitrarily large
    # external receipts merely because they share a tensor signature.
    if sum(t.numel() * t.element_size() for row in arrays for t in row) > (4 << 20):
        return None
    a, source, ff, spikes, weights, *proposals = (torch.stack(ts) for ts in zip(*arrays))
    a, source, ff, spikes = a[:, 0], source[:, 0], ff[:, :, 0], spikes[:, :, 0]
    active = torch.tensor(active, dtype=torch.bool, device=source.device)
    selected = source >= 0
    owner_support = active & (weights > 0) & (spikes > 0).any(-1)
    valid = (((source >= -2) & (source < n_zones)).all()
             & torch.isfinite(ff).all() & (torch.isfinite(a) & (a >= 0)).all()
             & ((spikes == 0) | (spikes == 1)).all()
             & (torch.isfinite(weights) & (weights >= 0)).all()
             & ((~active).unsqueeze(-1) * spikes == 0).all()
             & ((~active).unsqueeze(-1) * ff == 0).all()
             & ((a > 0) == (source != -1)).all() & (a <= 2).all()
             & ((~selected) | owner_support.gather(1, source.clamp(0, n_zones-1).long())).all())
    if proposals:
        proposal = proposals[0][:, 0]
        valid = valid & ((proposal >= -1) & (proposal < n_zones)).all() \
                      & ((~selected) | (proposal == source)).all()
    if not bool(valid):
        return None
    return previous


@torch.no_grad()
def grounded_zone_trace(frames, *, n_zones: int, width: int, bins: int,
                        expected_population: int | None = None):
    """Exact native receipt validation with bounded packed predicates.

    The native fast path performs the same semantic checks as the reference
    while reducing independent host scalar decisions. Leave the per-frame
    scatter, multiplication and temporal pooling operation order unchanged.
    Legacy, heterogeneous, unusual or malformed receipts use the reference.
    """
    def reference():
        return _grounded_zone_trace_reference(frames, n_zones=n_zones, width=width,
                                               bins=bins, expected_population=expected_population)
    if (not isinstance(frames, (list, tuple)) or len(frames) < 3
            or any(type(n) is not int or n < 1 for n in (n_zones, width, bins))
            or (expected_population is not None and
                (type(expected_population) is not int or expected_population < 1))):
        return reference()
    previous = None
    # Bound pack memory by at most 16 physical frames. No retained cache.
    for start in range(0, len(frames), 16):
        previous = _native_fast_chunk(frames[start:start+16], n_zones, width,
                                      expected_population, previous)
        if previous is None:
            return reference()
    samples = []
    for frame in frames:
        a, source, ff = frame.mesh_activity, frame.mesh_final_source, frame.zone_afferents
        mass = a.new_zeros(n_zones)
        mass.scatter_add_(0, source[0].long().clamp_min(0), a[0] * (source[0] >= 0))
        samples.append(mass[:, None] * ff[:, 0, :])
    trace = torch.stack(samples)
    pooled = F.adaptive_avg_pool1d(trace.movedim(0, -1), bins).movedim(-1, 0).contiguous()
    if not bool(torch.isfinite(pooled).all()):
        raise ValueError("Nonfinite grounded speech pooling result")
    return pooled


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
