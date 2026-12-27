"""Event-side batch kernel and local adjoint for coincidence SLL.

Lanes share E, T and W, never histories or physiological clocks. Equal-dwell
buckets avoid padding which would change the native adaptive pooling intervals.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _pool(tensor, bins):
    # [batch, ticks, channels] -> [batch, bins, channels]
    return F.adaptive_avg_pool1d(tensor.transpose(1, 2), bins).transpose(1, 2)


def validate_code(loop):
    if loop.trace_control != "native" or loop.mode != "normal":
        raise ValueError("This kernel requires native coincidence events")
    if loop.architecture_id in (loop.ROLE_PRODUCT,loop.SCENE):
        from .role_product import validate_product
        validate_product(getattr(loop,"role_basis",None))
        if loop.architecture_id==loop.SCENE:
            from .partner_trace import validate_gate
            validate_gate(getattr(loop,"partner_gate",None))
    elif loop.architecture_id != loop.ARCHITECTURE:
        raise ValueError("Unsupported coincidence representation for local credit")


def packets(frames):
    """No labels or token IDs are part of the sensory packet."""
    ticks = [f.tick_id for f in frames]
    if not ticks or any(b <= a for a, b in zip(ticks, ticks[1:])):
        raise ValueError("Expected ordered physical frames")
    return (torch.cat([f.mesh_activity for f in frames]),
            torch.cat([f.mesh_final_source for f in frames]),
            torch.stack([f.zone_afferents[:, 0, :] for f in frames]),
            torch.stack([f.spikes_by_zone[:, 0, :] for f in frames]))


@torch.no_grad()
def encode(loop, activity, sources, afferents, spikes, previous, onset, *, partner=None):
    """Return all features + final event availability without touching the loop."""
    validate_code(loop)
    b, t, p = activity.shape
    z = loop.moe_cortex.n_columns
    n = loop.temporal_bins
    if (not b or not t or p != loop.mesh_population_size or sources.shape != activity.shape
            or sources.dtype not in (torch.int32, torch.int64) or afferents.shape != (b,t,z,64)
            or spikes.shape != (b,t,z,p) or previous.shape != (b,64)
            or onset.shape != (b,) or onset.dtype != torch.bool):
        raise ValueError("Invalid physical packet shape or source type")
    winners = sources >= 0
    legal = ((sources >= -2) & (sources < z)).all()
    source_idx = sources.long().clamp(0, z-1)
    fired = (spikes > 0).any(-1).gather(2, source_idx)
    if not (legal & (~winners | fired).all() & torch.isfinite(activity).all()
            & (activity >= 0).all() & torch.isfinite(afferents).all()
            & torch.isfinite(previous).all() & torch.isfinite(spikes).all()):
        raise ValueError("Invalid packet or winner lacking same-tick cortical spike")
    mass = activity.new_zeros(b,t,z)
    mass.scatter_add_(2, source_idx, activity * winners)
    pre = _pool((mass.unsqueeze(-1) * afferents).flatten(2), n)
    u = F.normalize(pre.reshape(b,n,z,64).sum((1,2)), dim=1)
    prior = torch.where((~onset & u.ne(0).any(-1))[:, None], previous, 0.)
    history = F.normalize(u + prior.roll(1, dims=1), dim=1)
    E = loop.mesh_vector_encoder.to(activity)
    T = loop.temporal_encoder.to(activity)
    basis = E.reshape(-1,128,loop.mesh_vector_dim).sum(0)
    binding = F.normalize((torch.cat((u,prior),1) @ basis).square(),dim=1)
    live = winners.any(2)
    pop = torch.where(live.unsqueeze(-1),activity,0.)
    projected = _pool(pop @ E,n).mean(1) @ T
    if loop.architecture_id in (loop.ROLE_PRODUCT,loop.SCENE):
        from .role_product import _product
        projected = torch.where(onset[:,None], _product(u,loop.role_basis), projected)
    rates = _pool(pop,n).abs().mean(2) * loop.rate_feature_scale
    result = torch.cat((u,history,binding,projected,rates),1)
    if loop.architecture_id==loop.SCENE:
        from .partner_trace import scene_read
        if partner is None:
            raise ValueError("Each scene stream requires its own previous trace")
        extra=scene_read(result,partner,loop.partner_gate)
        result=torch.cat((result,torch.where(onset[:,None],0.,extra)),1)
    elif partner is not None:
        raise ValueError("Unexpected partner trace")
    fresh = live.any(1)
    return torch.where(fresh[:,None], result, 0.), fresh


def _unit_vjp(raw, cotangent):
    norm = raw.norm()
    if norm <= 1e-12:
        # No direction was conveyed by a silent contact. Do not amplify it.
        return torch.zeros_like(raw)
    unit = raw / norm
    return (cotangent - unit * (unit @ cotangent)) / norm


@torch.no_grad()
def local_credit(loop, frames, previous, onset, credit, *, propagate_recurrent: bool = False):
    """Local transpose with fixed final sources, detached previous history.

    E serves both the temporal population path and the grouped coincidence
    basis. Both receive credit. Mesh winner *indices* are discrete and fixed.
    The existing Mesh receiver still owns all eligibility, timing and DA gates.
    When ``propagate_recurrent=True`` (opt-in e-prop/OTTT-style single-step
    bridge), cells won by recurrence (``src == -2``) route attenuated credit
    back across ``recurrent_targets`` x ``recurrent_connection_weights``.
    """
    validate_code(loop)
    a, src, ff, _ = packets(frames)
    z = ff.shape[1]
    n = loop.temporal_bins
    E = loop.mesh_vector_encoder
    u = loop.last_features[:64]
    if loop.architecture_id==loop.SCENE and not onset:
        from .partner_trace import scene_credit
        credit=scene_credit(loop.last_features,loop.partner_trace,loop.partner_gate,credit)
    prior = torch.zeros_like(u) if onset or not u.any() else previous
    pre = torch.cat((u, prior))
    basis = E.reshape(-1,128,loop.mesh_vector_dim).sum(0)
    raw = pre @ basis
    dc = 2 * raw * _unit_vjp(raw.square(),credit[128:384])
    basis_update = torch.outer(pre,dc).repeat(E.size(0)//128,1)
    du = credit[:64] + _unit_vjp(u + prior.roll(1),credit[64:128]) + (basis @ dc)[:64]
    product_onset = onset and loop.architecture_id in (loop.ROLE_PRODUCT,loop.SCENE)
    if product_onset:
        # On this step the contrast population *replaces* the temporal
        # projection. Its credit follows the afferent, never both paths.
        from .role_product import product_credit
        du = du + product_credit(u,loop.role_basis,credit[384:512])
    idx = src.long().clamp_min(0)
    mass = a.new_zeros(len(frames), z).scatter_add_(1,idx,a*(src>=0))
    field = _pool((ff * mass[:,:,None]).flatten(1)[None],n).reshape(n,z,64)
    dp = _unit_vjp(field.sum((0,1)),du)
    aff_tick = loop._temporal_bin_credit_to_ticks(dp.expand(n,-1),len(frames))
    dmass = (ff * aff_tick[:,None,:]).sum(2)
    direct = dmass.gather(1,idx) * (src>=0)
    if propagate_recurrent:
        mesh = getattr(loop.moe_cortex, "synaptic_mesh", None)
        if mesh is not None:
            rt = mesh.recurrent_targets.to(device=direct.device, dtype=torch.long)
            rw = mesh.recurrent_connection_weights.to(device=direct.device, dtype=direct.dtype)
            rec_mask = (src == -2).to(direct.dtype)
            # Single-step local adjoint of recurrent_identity (0.85) + recurrent_graph (0.15).
            # dmass is [T, Z]; use zone-neutral mean credit across zones for src == -2
            # so recurrently won cells never alias zone 0.
            rec_post = dmass.mean(dim=1, keepdim=True) * rec_mask * float(mesh.base_retention)
            rec_graph_back = (rec_post[:, rt] * rw.unsqueeze(0)).sum(dim=-1)
            rec_back = 0.85 * rec_post + 0.15 * rec_graph_back
            direct = direct + rec_back
    latent = credit.new_zeros((n,128)) if product_onset else credit[384:512].expand(n,-1) / n
    return latent, credit[512:516], direct, basis_update
