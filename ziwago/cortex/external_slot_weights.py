"""Constrain outside-trained synaptic candidates to the native zone contract.

This is a method-independent export boundary, not a simulator or a BPTT
implementation. An external differentiable trainer can use the projection on
its own device and optimize its own objective/temporal dynamics. Only candidate
slow weights are produced; no live tick, state reset, topology growth, or live
assignment occurs here. The actual slot loader must still check manifest SHA,
learning-rule compatibility, all payload paths, and retention before import.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch

ZONE_SYNAPSES = ("w_ff", "w_fb", "w_rec")
SAME_RULE_ID = "batched-local-three-factor-option-A"


@dataclass(frozen=True)
class ZoneSlowCandidate:
    weights: dict[str, torch.Tensor]
    report: dict[str, Any]


def _reference(synapse, proposed):
    """Use actual GenesisSynapse geometry, polarity, and pin/scaffold policy."""
    existing = synapse.w_slow
    mask = synapse.mask
    mutable = synapse._mutable_weight_mask()
    low, high = map(float, synapse._slow_weight_bounds())
    shape = (synapse.n_post, synapse.n_pre)
    if (not torch.is_tensor(proposed) or not proposed.is_floating_point()
            or tuple(proposed.shape) != shape or not torch.isfinite(proposed).all()
            or not torch.is_tensor(existing) or not existing.is_floating_point()
            or tuple(existing.shape) != shape or not torch.isfinite(existing).all()
            or not torch.is_tensor(mask) or mask.dtype != torch.bool or mask.shape != existing.shape
            or not torch.is_tensor(mutable) or mutable.dtype != torch.bool or mutable.shape != existing.shape
            or bool((mutable & ~mask).any()) or not math.isfinite(low) or not math.isfinite(high) or low > high):
        raise ValueError("Invalid native synapse reference or externally proposed weight")
    if bool((existing[~mask] != 0).any()) or bool(((existing[mask] < low) | (existing[mask] > high)).any()):
        raise ValueError("Native reference violates its own structural mask or weight bounds")
    return existing.detach().to(proposed), mask.to(proposed.device), mutable.to(proposed.device), low, high


def project_slow_weights(synapse, proposed: torch.Tensor) -> torch.Tensor:
    """Differentiable projection in the external trainer's dtype/device.

    Use at the optimizer/export boundary, not inside every physical tick.
    This enforces bounds and anatomical/prior protected edges. It uses no
    mutation, no `.learn`, and no tick. Gradients propagate through mutable
    in-range weights only. Projection can be part of a surrogate optimizer;
    it does not make the actual discrete neuron/chemistry equations BPTT-safe.
    """
    existing, mask, mutable, low, high = _reference(synapse, proposed)
    return torch.where(mask, torch.where(mutable, proposed.clamp(low, high), existing),
                       torch.zeros((), dtype=proposed.dtype, device=proposed.device))


@torch.no_grad()
def compile_zone_slow_weights(column, candidate_by_name: Mapping[str, torch.Tensor], *,
                              learning_rule_id: str,
                              live_refinement_mode: str,
                              allow_projection: bool = False) -> ZoneSlowCandidate:
    """Build native-dtype CPU-owned `w_slow` replacements, with a receipt.

    A caller may train just one pathway or all three. Other slot fields must
    come from the original authenticated source; masks/signs/geometry are not
    switched here. Default strict mode rejects candidates that alter any pin,
    inactive edge, or configured slow bound. Explicit projection mode repairs
    those constraints and reports the alteration rather than hiding it. A
    different learning rule requires chemistry-only refinement, irrespective
    of tensor similarity or successful serialization.
    """
    if (not isinstance(learning_rule_id, str) or not learning_rule_id.strip()
            or learning_rule_id != learning_rule_id.strip()):
        raise ValueError("Explicit nonempty learning_rule_id required")
    if (live_refinement_mode not in ("chemistry_gain_only", "same_rule_local")
            or (learning_rule_id != SAME_RULE_ID and live_refinement_mode != "chemistry_gain_only")):
        raise ValueError("A different external training rule requires chemistry_gain_only")
    if not isinstance(allow_projection, bool):
        raise ValueError("allow_projection must be explicit bool")
    if (not isinstance(candidate_by_name, Mapping) or not candidate_by_name
            or not set(candidate_by_name).issubset(ZONE_SYNAPSES)):
        raise ValueError("Provide one or more of w_ff, w_fb, w_rec")
    output = {}
    diagnostics = {}
    for name in ZONE_SYNAPSES:
        synapse = getattr(column, name)
        raw = candidate_by_name.get(name)
        if raw is None and name in candidate_by_name:
            raise ValueError(f"{name} candidate is missing")
        if raw is None:
            output[name] = synapse.w_slow.detach().cpu().clone()
            diagnostics[name] = {"status": "unchanged", "delta_l2": 0.0}
            continue
        existing, mask, mutable, low, high = _reference(synapse, raw)
        off_count = int((raw[~mask] != 0).sum())
        protected_count = int((raw[mask & ~mutable] != existing[mask & ~mutable]).sum())
        outside_count = int(((raw[mutable] < low) | (raw[mutable] > high)).sum())
        if not allow_projection and (off_count or protected_count or outside_count):
            raise ValueError(f"{name} candidate violates mask/protection/slow bounds")
        w = project_slow_weights(synapse, raw.detach())
        projection_delta = float((raw - w).float().norm())
        # Export to the receiver dtype on CPU. Restore protected values from
        # the native originals *after* conversion, avoiding a lower-precision
        # trainer round-trip for protected historical edges.
        original = synapse.w_slow.detach().cpu()
        native_mask = synapse.mask.cpu()
        native_mutable = synapse._mutable_weight_mask().cpu()
        w = torch.where(native_mutable, w.to(original), original).masked_fill(~native_mask, 0).clone()
        if not torch.isfinite(w).all() or bool(((w[native_mask] < low) | (w[native_mask] > high)).any()):
            raise ValueError(f"{name} result not representable within receiver dtype/bounds")
        norms = w.float().norm(dim=1)
        output[name] = w
        diagnostics[name] = {"status": "projected" if off_count or protected_count or outside_count else "accepted",
                             "off_mask_values_removed": off_count,
                             "protected_changes_rejected": protected_count,
                             "out_of_bounds_values_clipped": outside_count,
                             "projection_delta_l2_trainer_dtype": projection_delta,
                             "delta_l2": float((w.float() - original.float()).norm()),
                             "row_norm_min": float(norms.min()), "row_norm_max": float(norms.max()),
                             "shape": list(w.shape), "dtype": str(w.dtype),
                             "mutable_edges": int(native_mutable.sum())}
    return ZoneSlowCandidate(output, {
        "scope": "external candidate of fixed cortex slot slow weights; no import or live acceptance",
        "learning_rule_id": learning_rule_id,
        "live_learning_rule_id": SAME_RULE_ID,
        "live_refinement_mode": live_refinement_mode,
        "projection_allowed": allow_projection,
        "synapses": diagnostics,
        "all_other_payload_fields": "must remain in authenticated source slot",
        "assimilation_claimed": False,
    })
