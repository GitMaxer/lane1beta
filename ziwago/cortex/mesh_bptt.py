"""External masked BPTT for the native cortical Mesh recurrence.

The module is intentionally narrower than a differentiable organism: inputs
are fixed zonal spike rasters, routing/chemistry snapshots and an initial Mesh
population state, as in a replayed dwell. The only trainable parameters are
the existing sparse nonzero zonal and recurrent edge weights. We use ordinary
subgradients of the *native* max/clamp recurrence (no replacement with an ANN,
no pretend differentiable cortical spike generation).

Losses are evaluated outside the forward; fixed targets/zero-mask holes and
row geometry cannot change. A candidate is bound to the exact receiving
Mesh's initial persistent weights/coordinates. Installation is a two-weight
transaction at a caller-serialized tick boundary: no reset or state injection.
The rule differs from live local three-factor learning, so a candidate
requires chemistry_gain_only refinement. The caller must enforce that mode;
this helper does not turn off other organism learning paths by itself.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import torch
from torch import nn

from ziwago.organism.slot_binding import fingerprint_tensor

FORMAT = "ziwago.mesh-bptt-candidate.v1"
RULE_ID = "masked-mesh-bptt-v1"
REFINEMENT_MODE = "chemistry_gain_only"
WEIGHT_FIELDS = ("zone_connection_weights", "recurrent_connection_weights")
TARGET_FIELDS = ("zone_targets", "recurrent_targets")


def _hash_json(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def mesh_binding(mesh: Any) -> dict:
    retention = float(mesh.base_retention)
    if not math.isfinite(retention):
        raise ValueError("nonfinite Mesh retention")
    return {"n_zones": int(mesh.n_zones), "n_population": int(mesh.n_population),
            "connections_per_source": int(mesh.connections_per_source),
            "base_retention": retention,
            "fields": {name: fingerprint_tensor(getattr(mesh, name))
                       for name in (*TARGET_FIELDS, *WEIGHT_FIELDS)}}


def _validate_weights(weight: torch.Tensor, *, support: torch.Tensor | None = None) -> None:
    if (not isinstance(weight, torch.Tensor) or weight.dtype != torch.float32 or weight.ndim < 2
            or not bool(torch.isfinite(weight).all()) or bool((weight < 0).any())
            or bool((weight > 1).any())):
        raise ValueError("Mesh weights must be finite float32 values in [0,1]")
    live = weight > 0
    if support is not None and not torch.equal(live, support.to(weight.device)):
        raise ValueError("candidate would create or prune an edge")
    sums = weight.sum(dim=-1)
    occupied = live.any(dim=-1)
    if not bool(torch.isclose(sums[occupied], torch.ones_like(sums[occupied]), rtol=2e-5, atol=2e-6).all()):
        raise ValueError("Mesh occupied rows must sum to one")
    if bool((sums[~occupied] != 0).any()):
        raise ValueError("empty Mesh rows must stay zero")


def validate_geometry(zone_targets: torch.Tensor, recurrent_targets: torch.Tensor,
                      zone_weights: torch.Tensor, recurrent_weights: torch.Tensor) -> tuple[int, int, int]:
    if zone_targets.ndim != 3:
        raise ValueError("zone targets must have [zone,population,degree]")
    z, p, k = zone_targets.shape
    if z < 1 or p < 1 or k < 1 or k > p:
        raise ValueError("invalid sparse Mesh geometry")
    if (tuple(recurrent_targets.shape) != (p, k) or zone_weights.shape != zone_targets.shape
            or recurrent_weights.shape != recurrent_targets.shape):
        raise ValueError("sparse target/weight geometry differs")
    for targets in (zone_targets, recurrent_targets):
        if targets.dtype != torch.long or bool(((targets < 0) | (targets >= p)).any()):
            raise ValueError("Mesh target indices out of range")
        sorted_targets = targets.sort(dim=-1).values
        if bool((sorted_targets[..., 1:] == sorted_targets[..., :-1]).any()):
            raise ValueError("duplicate targets in one sparse row")
    _validate_weights(zone_weights)
    _validate_weights(recurrent_weights)
    return z, p, k


def masked_rows(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Positive normalized extant edges; exact zeros including empty rows."""
    if logits.shape != support.shape or support.dtype != torch.bool:
        raise ValueError("mask shape/dtype mismatch")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("nonfinite edge logits")
    active = support.any(dim=-1, keepdim=True)
    # The finite range keeps every supported edge strictly positive in FP32.
    # Empty rows must not execute a softmax over all -inf.
    masked = logits.clamp(-30.0, 30.0).masked_fill(~support, -torch.inf)
    safe = torch.where(active, masked, torch.zeros_like(masked))
    return torch.softmax(safe, dim=-1).masked_fill(~support, 0.0)


def _check_inputs(spikes, state, routing, chemistry, prediction_error, globals_, z, p):
    if spikes.ndim != 4 or tuple(spikes.shape[2:]) != (z, p):
        raise ValueError("spikes require [lane,tick,zone,population]")
    b, t = spikes.shape[:2]
    shapes = ((state, (b, p)), (routing, (b, t, z)),
              (chemistry, (b, t, z, 3)), (prediction_error, (b, t, z)), (globals_, (b, t, 4)))
    if b < 1 or t < 1 or any(tuple(value.shape) != shape for value, shape in shapes):
        raise ValueError("invalid lane state/control geometry")
    values = (spikes, state, routing, chemistry, prediction_error, globals_)
    if any(v.dtype != torch.float32 or v.device != spikes.device or not bool(torch.isfinite(v).all())
           for v in values):
        raise ValueError("all replay inputs must be same-device finite float32")
    if bool((spikes < 0).any()) or bool((state < 0).any()) or bool((state > 2).any()):
        raise ValueError("invalid source or population activity")
    if bool((globals_[..., 2] < 0).any()) or bool((globals_[..., 3] <= 0).any()):
        raise ValueError("NE level/reference outside native contract")


def recurrent_rollout(zone_targets: torch.Tensor, recurrent_targets: torch.Tensor,
                      zone_weights: torch.Tensor, recurrent_weights: torch.Tensor,
                      base_retention: float, spikes: torch.Tensor, initial_state: torch.Tensor,
                      routing: torch.Tensor, chemistry: torch.Tensor,
                      prediction_error: torch.Tensor, global_modulators: torch.Tensor,
                      *, validate: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable native forward equations; no padding/hidden state reset.

    All complete lanes share anatomy and weights, but have independent
    chemistry, routing, spike events and recurrent state. The globals last
    axis is [p_release, ACh, NE, NE_reference]. The exact native max and clamp
    remain causal; integer source identity is returned for parity checks only.
    Autograd through these functions uses the selected piecewise subgradients.
    """
    if validate:
        z, p, k = validate_geometry(zone_targets, recurrent_targets, zone_weights, recurrent_weights)
        _check_inputs(spikes, initial_state, routing, chemistry, prediction_error, global_modulators, z, p)
        if not math.isfinite(float(base_retention)):
            raise ValueError("nonfinite retention")
        if any(v.device != spikes.device for v in
               (zone_targets, recurrent_targets, zone_weights, recurrent_weights)):
            raise ValueError("topology and input devices differ")
    else:
        z, p, k = zone_targets.shape
    b, t = spikes.shape[:2]
    iz = zone_targets.unsqueeze(0).expand(b, -1, -1, -1).flatten(2)
    ir = recurrent_targets.unsqueeze(0).expand(b, -1, -1).flatten(1)
    release, ach, ne, ne_ref = global_modulators.unbind(-1)
    local = chemistry[..., 0].clamp(0, 1) / (1 + (chemistry[..., 1].clamp_min(0) / 0.35).square())
    gain = (1 + (ne / (ne + ne_ref) - 0.5).unsqueeze(-1) * prediction_error.clamp(0, 1)).clamp(0.5, 1.5)
    retention = (float(base_retention) * (0.75 + 0.5 * ach.clamp(0, 2))).clamp(0.35, 0.92)
    state = initial_state
    activities, sources = [], []
    for tick in range(t):
        events = spikes[:, tick].clamp_min(0).unsqueeze(-1) * zone_weights
        projected = spikes.new_zeros(b, z, p).scatter_add(2, iz, events.flatten(2))
        qualified = (projected * routing[:, tick, :, None].clamp_min(0)
                     * local[:, tick, :, None] * gain[:, tick, :, None]
                     * release[:, tick, None, None].clamp(0, 2))
        winner, source_zone = qualified.max(dim=1)
        flow = state.new_zeros(b, p).scatter_add(
            1, ir, (state.unsqueeze(-1) * recurrent_weights).flatten(1))
        recurrent = retention[:, tick, None] * (0.85 * state + 0.15 * flow)
        state = torch.maximum(winner, recurrent).clamp(0, 2)
        source_zone = torch.where(winner > 0, source_zone, -1)
        sources.append(torch.where(state > 0, torch.where(recurrent > winner, -2, source_zone), -1))
        activities.append(state)
    return torch.stack(activities, dim=1), torch.stack(sources, dim=1)


class MaskedMeshBPTT(nn.Module):
    """External trainable view of an existing Mesh, never its mutable owner."""

    def __init__(self, mesh: Any, *, train_recurrent: bool = True):
        super().__init__()
        self.binding = mesh_binding(mesh)
        zt, rt = (getattr(mesh, name).detach().clone() for name in TARGET_FIELDS)
        zw, rw = (getattr(mesh, name).detach().clone() for name in WEIGHT_FIELDS)
        validate_geometry(zt, rt, zw, rw)
        self.base_retention = float(mesh.base_retention)
        self.register_buffer("zone_targets", zt)
        self.register_buffer("recurrent_targets", rt)
        self.register_buffer("zone_support", zw > 0)
        self.register_buffer("recurrent_support", rw > 0)
        self.register_buffer("initial_recurrent_weights", rw)
        self.zone_logits = nn.Parameter(zw.clamp_min(torch.finfo(zw.dtype).tiny).log())
        self.recurrent_logits = nn.Parameter(
            rw.clamp_min(torch.finfo(rw.dtype).tiny).log(), requires_grad=train_recurrent)
        self.train_recurrent = bool(train_recurrent)

    def weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        zw = masked_rows(self.zone_logits, self.zone_support)
        rw = (masked_rows(self.recurrent_logits, self.recurrent_support) if self.train_recurrent
              else self.initial_recurrent_weights)
        return zw, rw

    def forward(self, spikes, initial_state, routing, chemistry, prediction_error, global_modulators,
                *, validate: bool = True):
        if validate:
            z, p, _ = self.zone_targets.shape
            _check_inputs(spikes, initial_state, routing, chemistry, prediction_error, global_modulators, z, p)
            if spikes.device != self.zone_targets.device:
                raise ValueError("model and replay devices differ")
        zw, rw = self.weights()
        return recurrent_rollout(self.zone_targets, self.recurrent_targets, zw, rw, self.base_retention,
                                 spikes, initial_state, routing, chemistry, prediction_error, global_modulators,
                                 validate=False)

    def candidate(self) -> dict:
        return create_candidate(self.binding, *self.weights())


def create_candidate(binding: dict, zone_weights: torch.Tensor,
                     recurrent_weights: torch.Tensor) -> dict:
    payload = {name: weight.detach().cpu().contiguous().clone()
               for name, weight in zip(WEIGHT_FIELDS, (zone_weights, recurrent_weights), strict=True)}
    for value in payload.values():
        _validate_weights(value)
    manifest = {"format": FORMAT, "slot_type": "mesh",
                "learning_rule_id": RULE_ID, "live_refinement_mode": REFINEMENT_MODE,
                "receiver_binding": binding,
                "weights": {name: fingerprint_tensor(value) for name, value in payload.items()}}
    manifest["payload_sha256"] = _hash_json(manifest)
    return {"manifest": manifest, "payload": payload}


def validate_candidate(mesh: Any, candidate: dict) -> dict:
    """All manifest, base-weight and anatomical checks precede mutation."""
    if not isinstance(candidate, dict) or set(candidate) != {"manifest", "payload"}:
        raise ValueError("invalid Mesh candidate")
    manifest = candidate["manifest"]
    payload = candidate["payload"]
    fields = {"format", "slot_type", "learning_rule_id", "live_refinement_mode",
              "receiver_binding", "weights", "payload_sha256"}
    if not isinstance(manifest, dict) or set(manifest) != fields:
        raise ValueError("invalid Mesh candidate manifest")
    if (manifest["format"] != FORMAT or manifest["slot_type"] != "mesh"
            or manifest["learning_rule_id"] != RULE_ID or manifest["live_refinement_mode"] != REFINEMENT_MODE):
        raise ValueError("candidate rule/refinement contract mismatch")
    if manifest["payload_sha256"] != _hash_json({k: v for k, v in manifest.items() if k != "payload_sha256"}):
        raise ValueError("candidate manifest digest mismatch")
    if manifest["receiver_binding"] != mesh_binding(mesh):
        raise ValueError("receiving Mesh topology or source persistent weights changed")
    if not isinstance(payload, dict) or set(payload) != set(WEIGHT_FIELDS):
        raise ValueError("candidate payload fields differ")
    for name in WEIGHT_FIELDS:
        old, new = getattr(mesh, name), payload[name]
        if not isinstance(new, torch.Tensor) or old.shape != new.shape or new.dtype != old.dtype:
            raise ValueError("candidate weight geometry/dtype mismatch")
        if fingerprint_tensor(new) != manifest["weights"][name]:
            raise ValueError("candidate weight digest mismatch")
        _validate_weights(new, support=old > 0)
    return manifest


def _dynamic_fingerprint(mesh: Any) -> dict:
    return {**{name: fingerprint_tensor(getattr(mesh, name))
               for name in ("population_state", "eligibility", "recurrent_eligibility")},
            "last_tick_id": int(mesh.last_tick_id), "total_steps": int(mesh.total_steps),
            "total_updates": int(mesh.total_updates), "last_update_norm": float(mesh.last_update_norm)}


@torch.no_grad()
def install_candidate(mesh: Any, candidate: dict, *, expected_tick: int,
                      live_refinement_mode: str) -> dict:
    """Install at an externally serialized tick boundary; preserve live state.

    The caller must hold the organism's execution boundary and enforce the
    declared chemistry-only refinement (i.e. not invoke incompatible local
    synaptic learning). Matching fingerprints prove this Mesh binding, not
    whole-organism compatibility or identity across arbitrary constructors.
    """
    if live_refinement_mode != REFINEMENT_MODE:
        raise ValueError("BPTT candidate requires chemistry_gain_only")
    if isinstance(expected_tick, bool) or not isinstance(expected_tick, int) or mesh.last_tick_id != expected_tick:
        raise ValueError("stale receiving Mesh tick")
    manifest = validate_candidate(mesh, candidate)
    before_dynamic = _dynamic_fingerprint(mesh)
    old = {name: getattr(mesh, name).detach().clone() for name in WEIGHT_FIELDS}
    staged = {name: candidate["payload"][name].to(getattr(mesh, name)).clone()
              for name in WEIGHT_FIELDS}
    if mesh.last_tick_id != expected_tick or mesh_binding(mesh) != manifest["receiver_binding"]:
        raise ValueError("Mesh tick or persistent state changed while staging candidate")
    try:
        # Keep the existing Tensor owner identities; no other field is touched.
        for name in WEIGHT_FIELDS:
            getattr(mesh, name).copy_(staged[name])
        for name in WEIGHT_FIELDS:
            if fingerprint_tensor(getattr(mesh, name)) != manifest["weights"][name]:
                raise RuntimeError("installed Mesh weight digest mismatch")
        if _dynamic_fingerprint(mesh) != before_dynamic:
            raise RuntimeError("Mesh advanced during installation; use a serialized tick boundary")
    except BaseException:
        for name, value in old.items():
            getattr(mesh, name).copy_(value)
        raise
    return {"status": "MESH_WEIGHTS_INSTALLED", "tick": expected_tick,
            "payload_sha256": manifest["payload_sha256"], "live_refinement_mode": REFINEMENT_MODE,
            "state_preserved": True,
            "weight_l2_delta": {name: float((getattr(mesh, name) - old[name]).norm())
                                for name in WEIGHT_FIELDS},
            "whole_organism_parity_proven": False}
