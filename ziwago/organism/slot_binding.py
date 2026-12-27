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

_FLOAT_DTYPES = {"torch.float16", "torch.bfloat16", "torch.float32", "torch.float64"}
# Known native coordinate contracts, expressed independently of seed/size.
_RECEIPT_SPEC = {
    COORDINATE_PATHS[0]: (3, _FLOAT_DTYPES),
    COORDINATE_PATHS[1]: (3, {"torch.uint8"}),
    COORDINATE_PATHS[2]: (2, _FLOAT_DTYPES),
    COORDINATE_PATHS[3]: (3, {"torch.int64"}),
    COORDINATE_PATHS[4]: (2, {"torch.int64"}),
    COORDINATE_PATHS[5]: (2, {"torch.int32", "torch.int64"}),
    STATE_PATHS[0]: (2, _FLOAT_DTYPES),
    STATE_PATHS[1]: (1, _FLOAT_DTYPES),
}


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _valid_receipt(path: str, receipt: Any) -> bool:
    if not isinstance(receipt, Mapping) or set(receipt) != {"shape", "dtype", "sha256"}:
        return False
    rank, dtypes = _RECEIPT_SPEC[path]
    shape = receipt["shape"]
    dtype = receipt["dtype"]
    return (isinstance(shape, list) and len(shape) == rank
            and all(type(n) is int and n > 0 for n in shape)
            and isinstance(dtype, str) and dtype in dtypes
            and _is_sha256(receipt["sha256"]))


def _geometry_conflicts(receipts: Mapping[str, Any]) -> set[str]:
    """Cross-check shape relationships without assuming a particular scale."""
    shapes = {p: r["shape"] for p, r in receipts.items()}
    micro, bins, proj, zone, recurrent, lag = COORDINATE_PATHS
    router, theta = STATE_PATHS
    invalid: set[str] = set()

    def same(a, b, predicate):
        if a in shapes and b in shapes and not predicate(shapes[a], shapes[b]):
            invalid.update((a, b))

    same(micro, bins, lambda a,b: a[0] == b[1] and b[2] <= a[1])
    same(micro, proj, lambda a,b: a[0]*a[1] == b[1])
    same(proj, router, lambda a,b: a[0] == b[1])
    same(zone, recurrent, lambda a,b: a[1:] == b)
    same(zone, router, lambda a,b: a[0] == b[0])
    same(zone, lag, lambda a,b: a[0] == b[0])
    same(router, theta, lambda a,b: a[0] == b[0])
    same(router, lag, lambda a,b: a[0] == b[0])
    same(theta, lag, lambda a,b: a[0] == b[0])
    if micro in shapes and (shapes[micro][0] > 8 or shapes[micro][1] > 256):
        invalid.add(micro)
    if bins in shapes and (shapes[bins][1] > 8 or shapes[bins][2] > 16):
        invalid.add(bins)
    if zone in shapes and shapes[zone][2] > shapes[zone][1]:
        invalid.add(zone)
    if recurrent in shapes and shapes[recurrent][1] > shapes[recurrent][0]:
        invalid.add(recurrent)
    if lag in shapes and shapes[lag][0] != shapes[lag][1]:
        invalid.add(lag)
    return invalid


def _address_values_valid(organism: Any, path: str, tensor: torch.Tensor) -> bool:
    # Called on already typed, positive-shape CPU tensors. A fingerprint
    # of impossible native addresses would be a record of corruption, not
    # a verified coordinate dependency.
    if path == COORDINATE_PATHS[1]:
        micro = _get(organism, COORDINATE_PATHS[0])
        if not isinstance(micro, torch.Tensor) or micro.ndim != 3:
            return False
        width = micro.shape[1]
        return 0 < width <= 256 and (width == 256 or bool((tensor < width).all()))
    if path == COORDINATE_PATHS[3]:
        low, high = map(int, torch.aminmax(tensor))
        return 0 <= low and high < tensor.shape[1]
    if path == COORDINATE_PATHS[4]:
        low, high = map(int, torch.aminmax(tensor))
        return 0 <= low and high < tensor.shape[0]
    if path == COORDINATE_PATHS[5]:
        if tensor.shape[0] != tensor.shape[1] or bool((tensor.diagonal() != 0).any()):
            return False
        ring = _get(organism, "moe_cortex.lag_plv_router").ring_len
        off = tensor[~torch.eye(tensor.shape[0], dtype=torch.bool, device=tensor.device)]
        return (type(ring) is int and ring > 0
                and bool(((off > 0) & (off < ring)).all()))
    return True


def _usable_dependencies(value: Mapping[str, Any]) -> tuple[dict[str,Any], Any]:
    unknown = value.get("unknown", [])
    if not isinstance(unknown, list) or not all(isinstance(p, str) for p in unknown):
        return {}, None
    blocked = set(unknown)
    usable = {}
    for group, paths in (("coordinates", COORDINATE_PATHS), ("routing_state", STATE_PATHS)):
        entries = value.get(group)
        if not isinstance(entries, Mapping):
            continue
        for path in paths:
            record = entries.get(path)
            if path not in blocked and _valid_receipt(path, record):
                usable[path] = record
    for path in _geometry_conflicts(usable):
        usable.pop(path)
    tokenizer = value.get("tokenizer_sha256")
    return usable, tokenizer if "tokenizer_sha256" not in blocked and _is_sha256(tokenizer) else None


def _get(root: Any, path: str) -> Any:
    for key in path.split("."):
        root = getattr(root, key)
    return root


def fingerprint_tensor(tensor: torch.Tensor) -> dict[str, Any]:
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or tensor.is_complex() or tensor.is_quantized):
        raise ValueError("binding dependency must be a dense real tensor")
    cpu = tensor.detach().cpu().resolve_neg().contiguous()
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
    all_paths = COORDINATE_PATHS + STATE_PATHS
    for path in all_paths:
        try:
            raw = _get(organism, path)
            if (not isinstance(raw, torch.Tensor) or raw.layout != torch.strided
                    or raw.is_complex() or raw.is_quantized):
                continue
            cpu = raw.detach().cpu().resolve_neg().contiguous()
            receipt = fingerprint_tensor(cpu)
            if _valid_receipt(path, receipt) and _address_values_valid(organism, path, cpu):
                fields[path] = receipt
        except (AttributeError, ValueError, TypeError):
            continue
    for path in _geometry_conflicts(fields):
        fields.pop(path)
    unknown = [path for path in all_paths if path not in fields]
    tokenizer = getattr(organism, "tokenizer_sha256", None)
    if not _is_sha256(tokenizer):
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
    if (not isinstance(expected, Mapping) or not isinstance(actual, Mapping)
            or expected.get("schema") != BINDING_SCHEMA or actual.get("schema") != BINDING_SCHEMA):
        raise ValueError("unsupported or missing binding dependency schema")
    left, left_tokenizer = _usable_dependencies(expected)
    right, right_tokenizer = _usable_dependencies(actual)
    missing = []
    mismatches = []
    dynamic = []
    for group, paths in (("coordinates", COORDINATE_PATHS), ("routing_state", STATE_PATHS)):
        for path in paths:
            if path not in left or path not in right:
                missing.append(path)
            elif left[path] != right[path]:
                (mismatches if group == "coordinates" else dynamic).append(path)
    if left_tokenizer is None or right_tokenizer is None:
        missing.append("tokenizer_sha256")
    elif left_tokenizer != right_tokenizer:
        mismatches.append("tokenizer_sha256")
    return {"coordinate_compatible": not mismatches and not missing,
            "same_routing_state": not dynamic and not missing,
            "coordinate_mismatches": mismatches, "routing_state_differences": dynamic,
            "unverified_dependencies": missing,
            "whole_organism_parity_proven": False}
