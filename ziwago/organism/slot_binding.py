"""Read-only fingerprints of the coordinate systems used by a slot.

A learned weight array is not portable just because its shape matches: a
new constructor may change the sensory basis or the destination of every
sparse mesh edge. These are compatibility observations, not a claim that
matching a few fields proves complete live parity. Never mutate the living
organism to make a fingerprint pass.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import torch

BINDING_SCHEMA = "ziwago.binding-dependencies.v1"
# Include fixed coordinate dependencies; homeostatic/learned router state is
# separately reported and can legitimately evolve after a successful import.
COORDINATE_PATHS = (
    "vsa_encoder.hashed_sdr.micro_weights",
    "vsa_encoder.base_active_bins",
    "vsa_encoder.w_proj",
    "moe_cortex.synaptic_mesh.zone_targets",
    "moe_cortex.synaptic_mesh.recurrent_targets",
    "moe_cortex.lag_plv_router.axonal_delays_ms",
)
STATE_PATHS = (
    "moe_cortex.w_router",
    "moe_cortex.homeostatic_expert_theta",
)


def _get(root: Any, path: str) -> Any:
    for key in path.split("."):
        root = getattr(root, key)
    return root


def fingerprint_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise ValueError("binding dependency must be a dense tensor")
    cpu = tensor.detach().cpu().contiguous()
    if cpu.is_floating_point() and not bool(torch.isfinite(cpu).all()):
        raise ValueError("nonfinite binding dependency")
    # Byte view, not numpy dtype conversion: works for bfloat16 as well.
    geometry = {"shape": list(cpu.shape), "dtype": str(cpu.dtype)}
    h = hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode())
    h.update(b"\0")
    h.update(memoryview(cpu.reshape(-1).view(torch.uint8).numpy()))
    return {**geometry, "sha256": h.hexdigest()}


def capture_binding_dependencies(organism: Any) -> dict[str, Any]:
    """Fingerprint all known dependencies; missing fields are explicitly unknown."""
    fields: dict[str, Any] = {}
    unknown: list[str] = []
    for path in COORDINATE_PATHS + STATE_PATHS:
        try:
            fields[path] = fingerprint_tensor(_get(organism, path))
        except (AttributeError, ValueError, TypeError):
            unknown.append(path)
    tokenizer = getattr(organism, "tokenizer_sha256", None)
    if not isinstance(tokenizer, str) or not tokenizer:
        unknown.append("tokenizer_sha256")
        tokenizer = None
    return {"schema": BINDING_SCHEMA, "tokenizer_sha256": tokenizer,
            "coordinates": {p: fields[p] for p in COORDINATE_PATHS if p in fields},
            "routing_state": {p: fields[p] for p in STATE_PATHS if p in fields},
            "unknown": unknown}


def compare_binding_dependencies(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    """Separate semantic coordinate mismatches from dynamic routing differences.

    Absence of an expected digest (legacy slot) never passes compatibility.
    A routing-state difference does not prove a coordinate mismatch but must
    be investigated via an actual matched-state, routed probe.
    """
    if expected.get("schema") != BINDING_SCHEMA or actual.get("schema") != BINDING_SCHEMA:
        raise ValueError("unsupported or missing binding dependency schema")
    missing = []
    mismatches = []
    dynamic = []
    for group, paths in (("coordinates", COORDINATE_PATHS), ("routing_state", STATE_PATHS)):
        left, right = expected.get(group) or {}, actual.get(group) or {}
        for path in paths:
            if path not in left or path not in right:
                missing.append(path)
            elif left[path] != right[path]:
                (mismatches if group == "coordinates" else dynamic).append(path)
    if not expected.get("tokenizer_sha256") or not actual.get("tokenizer_sha256"):
        missing.append("tokenizer_sha256")
    elif expected["tokenizer_sha256"] != actual["tokenizer_sha256"]:
        mismatches.append("tokenizer_sha256")
    return {"coordinate_compatible": not mismatches and not missing,
            "same_routing_state": not dynamic and not missing,
            "coordinate_mismatches": mismatches, "routing_state_differences": dynamic,
            "unverified_dependencies": missing,
            "whole_organism_parity_proven": False}
