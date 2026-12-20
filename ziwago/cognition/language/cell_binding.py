"""Attribute fresh Mesh activity to sending cortical cells before pooling."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def source_mass(spikes, targets, weights, activity, source):
    """Split each final zonal winner among its true presynaptic edges.

    Zone-specific factors multiply every edge of a zone equally. Their effect
    and the final clip are already in activity. The within-winner proportions
    therefore use only the spike and edge weight. A recurrent winner contributes
    nothing, including when a weaker zonal proposal is present.
    """
    if (spikes.ndim != 2 or not spikes.numel() or targets.ndim != 3
            or targets.shape[:2] != spikes.shape or targets.shape != weights.shape
            or not targets.shape[2] or activity.shape != (spikes.shape[1],)
            or source.shape != activity.shape or targets.dtype != torch.long
            or source.dtype not in (torch.int32, torch.int64)
            or any(v.device != spikes.device for v in (targets, weights, activity, source))
            or not all(t.is_floating_point() and t.isfinite().all() and (t>=0).all()
                       for t in (spikes, weights, activity))
            or (source < -2).any() or (source >= len(spikes)).any()
            or (targets < 0).any() or (targets >= activity.numel()).any()):
        raise ValueError("Invalid single-batch Mesh provenance")
    if not (source >= 0).any():
        return torch.zeros_like(spikes)
    # Restrict the scatter to sparse rows. Keep original presynaptic indices.
    z,i = (spikes > 0).nonzero(as_tuple=True)
    posts = targets[z,i]
    edge = spikes[z,i,None] * weights[z,i] * (source[posts] == z[:,None])
    total = edge.new_zeros(activity.shape)
    total.scatter_add_(0, posts.flatten(), edge.flatten())
    won = source >= 0
    if ((total[won] <= 0).any() or (activity[won] <= 0).any()
            or not total.isfinite().all()):
        raise ValueError("Final winner has no positive presynaptic edge")
    # Normalize first to avoid division of an activity by a tiny total.
    fraction = edge / total.masked_fill(~won, 1)[posts]
    result = torch.zeros_like(spikes)
    result[z,i] = (fraction * activity[posts]).sum(dim=-1).to(result)
    return result


@torch.no_grad()
def bind_contacts(frames, *, control="cell"):
    """64 ON and 64 OFF channels, separated before combining cells and ticks.

    'rotate' is a paired negative control within the routed rows of each
    zone and tick. 'zone' replaces individual tuning by the shared FF vector
    at fixed row norm. Neither changes the actual cortical or Mesh dynamics.
    """
    if not frames or control not in ("cell","rotate","zone"):
        raise ValueError("Expected physical frames and a known contact code")
    total = frames[0].zone_afferents.new_zeros(128)
    previous = None
    for frame in frames:
        if previous is not None and frame.tick_id <= previous:
            raise ValueError("Unordered physical frames")
        previous = frame.tick_id
        mass = getattr(frame, "cell_source_mass", None)
        contacts = getattr(frame, "cell_contacts", None)
        ff = frame.zone_afferents
        spikes = frame.spikes_by_zone
        if (mass is None or not isinstance(contacts,dict) or mass.ndim != 2
                or spikes.shape != (len(mass),1,mass.shape[1])
                or mass.device != ff.device or spikes.device != ff.device
                or ff.shape != (len(mass),1,64) or not ff.isfinite().all()
                or not mass.isfinite().all() or (mass<0).any()
                or not spikes.isfinite().all() or ((mass>0)&(spikes[:,0]<=0)).any()
                or any(z not in contacts for z in (mass>0).any(1).nonzero().flatten().tolist())):
            raise ValueError("Missing or malformed cell provenance")
        for zone, (indices, values) in contacts.items():
            if (type(zone) is not int or not 0 <= zone < len(mass)
                    or indices.ndim != 1 or indices.dtype != torch.long
                    or indices.device != mass.device or values.device != mass.device
                    or values.shape != (len(indices),64) or not values.isfinite().all()
                    or (indices < 0).any() or (indices >= mass.shape[1]).any()
                    or (indices[1:] <= indices[:-1]).any()
                    or (frame.spikes_by_zone[zone,0,indices] <= 0).any()):
                raise ValueError("Invalid sending cell identity or contact shape")
            routed = mass[zone, indices]
            keep = routed > 0
            c = values[keep]
            if not len(c):
                continue
            if control == "rotate":
                c = c.roll(1, dims=0)
            elif control == "zone":
                c = c.norm(dim=1, keepdim=True) * F.normalize(ff[zone,0], dim=0)
            # Opposing synaptic contributions must not cancel before binding.
            signed = torch.cat((c.clamp_min(0), (-c).clamp_min(0)), dim=1)
            total.add_(routed[keep] @ signed)
    return F.normalize(total, dim=0)


@torch.no_grad()
def bind_voltage(frames, *, representation="contact", history="intact"):
    """Pool only actual transmitting cells, once their temporal inputs are bound."""
    if not frames or representation not in ("contact","carrier") or history not in (
            "intact","current","past","rotate"):
        raise ValueError("Invalid integration scope")
    channel = int(representation == "carrier")
    previous_tick = None
    total = frames[0].spikes_by_zone.new_zeros(128)
    for frame in frames:
        rows = getattr(frame, "voltage_rows", None)
        mass = getattr(frame, "cell_source_mass", None)
        spikes = frame.spikes_by_zone
        if (previous_tick is not None and frame.tick_id <= previous_tick
                or not isinstance(rows, dict) or mass is None or mass.ndim != 2
                or spikes.shape != (len(mass),1,mass.shape[1])
                or mass.device != spikes.device or not torch.isfinite(mass).all()
                or not torch.isfinite(spikes).all() or (mass < 0).any()
                or ((mass > 0) & (spikes[:,0] <= 0)).any()
                or not set((mass > 0).any(1).nonzero().flatten().tolist()).issubset(rows)):
            raise ValueError("Missing or invalid voltage provenance")
        previous_tick = frame.tick_id
        for z, (ids, now, prior, rotated) in rows.items():
            if (type(z) is not int or not 0 <= z < len(mass) or ids.dtype != torch.long
                    or not torch.equal(ids, (spikes[z,0]>0).nonzero().flatten())
                    or any(v.shape != (len(ids),2,64) or v.device != mass.device
                           or not v.is_floating_point() or not torch.isfinite(v).all()
                           for v in (now,prior,rotated))):
                raise ValueError("Unmatched spike or voltage row")
            value = now[:, channel]
            if history == "intact":
                value = value + prior[:, channel]
            elif history == "rotate":
                value = value + rotated[:, channel]
            elif history == "past":
                value = prior[:, channel]
            signed = torch.cat((value.clamp_min(0), (-value).clamp_min(0)),1)
            total.add_(mass[z,ids] @ signed)
    return F.normalize(total, dim=0)
