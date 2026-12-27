"""Method-independent, exact-organism trainer handoff (stage-only).

A trainer receives detached tensors, not the living organism. The candidate
is pinned to the original paused runtime snapshot, including its seed, physical
clock, coordinates and RNG. Same shape/seed alone is never compatibility.

This is deliberately NOT a new runtime or the private slot-package codec. A
public checkout can produce/validate candidates without pretending an unknown
modality adapter exists. A disposable same-state receiver can run the gates;
no API here commits a candidate to a living original or changes its physics.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import re
import struct
import time
from typing import Any

import torch

from ziwago.cognition.language.role_vsa import operator_sha256

EXPORT_FORMAT = "ziwago.exact-organism-module-export.v1"
CANDIDATE_FORMAT = "ziwago.exact-organism-module-candidate.v1"
PLAN_FORMAT = "ziwago.reintegration-plan.v1"
SAME_RULE_ID = "batched-local-three-factor-option-A"
_CHUNK = 8 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,255}")


class HandoffError(ValueError):
    """Rejected before any assignment, or staged trial failed."""


def _logical_byte_chunk(chunk):
    cpu = chunk.detach().cpu().contiguous()
    # Resolve lazy value metadata only after the bounded host transfer. A
    # dtype bitcast does not resolve these flags and raises on a flagged view.
    if cpu.is_neg():
        cpu = cpu.resolve_neg()
    if cpu.is_conj():
        cpu = cpu.resolve_conj()
    return cpu.view(torch.uint8).numpy()


def _tensor_chunks(tensor):
    # Keep logical row-major bytes and bounded host transfers. A large strided
    # view is traversed by first-axis slices instead of cloning it wholesale.
    if tensor.numel() == 0:
        return
    # PyTorch's lazy complex negative materialization can produce different
    # signed-zero bits depending on the chunk layout (including when conjugate
    # is also set). Require an explicit unflagged materialization in that case;
    # normal dense complex and isolated conjugate views remain supported.
    if tensor.is_neg() and tensor.is_complex():
        raise HandoffError("Materialize a lazy complex negative tensor before fingerprinting")
    # CPU BF16 lazy neg can also canonicalize NaN payloads differently by
    # vectorization/chunk size. Preserve the digest's exact-bit contract
    # instead of silently choosing a chunk-dependent materialization.
    if tensor.is_neg() and tensor.dtype == torch.bfloat16:
        raise HandoffError("Materialize a lazy BF16 negative tensor before fingerprinting")
    if tensor.is_contiguous() or tensor.numel() * tensor.element_size() <= _CHUNK:
        flat = tensor.reshape(-1)
        size = max(1, _CHUNK // tensor.element_size())
        if flat.numel() <= size:
            # Most runtime metadata tensors are small. Avoid constructing a
            # tuple of split tensor views for a single logical byte chunk.
            yield _logical_byte_chunk(flat)
        else:
            # Keep the original multi-chunk path. A single host byte view
            # did not show a reliable performance benefit on large CPU tensors.
            for chunk in flat.split(size):
                yield _logical_byte_chunk(chunk)
    else:
        # Batch logical rows while keeping the same byte stream. Each packed
        # slice is at most _CHUNK bytes; a single larger row recurses as before.
        row_elements = tensor[0].numel()
        rows = max(1, _CHUNK // max(1, row_elements * tensor.element_size()))
        if rows > 1:
            for block in tensor.split(rows, dim=0):
                yield from _tensor_chunks(block)
        else:
            for row in tensor:
                yield from _tensor_chunks(row)


def data_sha256(value: Any, *, omit_paths=()) -> str:
    """Framed, typed logical digest of a data-only runtime tree or artifact.

    Tensor shape, dtype, ordered bytes, signed zeros and floating bit patterns
    are included; device/location and Python pointer identities are not. The
    production runtime snapshot defines the coverage (e.g. transient callbacks
    are outside it). Omitted fields use a marker, not arbitrary string filters.
    """
    omitted = {tuple(p) for p in omit_paths}
    seen_omissions = set()
    tensor_hashes = {}
    # Repeated dictionary attribute names are immutable text, never live
    # tensor values. Memoize only their framed sort-key hash within this call.
    string_key_hashes = {}
    def put(h, tag, raw=b""):
        h.update(tag)
        h.update(struct.pack(">Q", len(raw)))
        h.update(raw)
    def visit(h, child, path, *, key=False):
        if not key and path in omitted:
            seen_omissions.add(path)
            if not isinstance(child, torch.Tensor):
                raise HandoffError(f"Omitted runtime path is not a tensor: {path!r}")
            put(h, b"x")
        elif child is None:
            put(h, b"n")
        elif type(child) is bool:
            put(h, b"b", b"1" if child else b"0")
        elif type(child) is int:
            put(h, b"i", str(child).encode("ascii"))
        elif type(child) is float:
            put(h, b"f", struct.pack(">d", child))
        elif isinstance(child, str):
            put(h, b"s", child.encode("utf-8"))
        elif isinstance(child, bytes):
            put(h, b"y", child)
        elif isinstance(child, torch.Tensor) and not key:
            if child.layout != torch.strided or child.is_quantized:
                raise HandoffError("Only dense native runtime tensors can be fingerprinted")
            digest = tensor_hashes.get(id(child))
            if digest is None:
                inner = hashlib.sha256()
                for chunk in _tensor_chunks(child):
                    inner.update(memoryview(chunk))
                digest = inner.digest()
                tensor_hashes[id(child)] = digest
            put(h, b"t", str((str(child.dtype), tuple(child.shape))).encode("ascii") + b"\0" + digest)
        elif isinstance(child, tuple) or (not key and isinstance(child, list)):
            put(h, b"q" if isinstance(child, tuple) else b"l", struct.pack(">Q", len(child)))
            for i, element in enumerate(child):
                visit(h, element, path + (i,), key=key)
        elif isinstance(child, dict) and not key:
            put(h, b"d", struct.pack(">Q", len(child)))
            keys = []
            for k in child:
                # Exact str only: arbitrary subclasses, tuple/float and other
                # keys still use the original typed framing (e.g. signed zero).
                kd = string_key_hashes.get(k) if type(k) is str else None
                if kd is None:
                    kh = hashlib.sha256()
                    visit(kh, k, (), key=True)
                    kd = kh.digest()
                    if type(k) is str and len(string_key_hashes) < 4096:
                        string_key_hashes[k] = kd
                keys.append((kd, k))
            for _, k in sorted(keys, key=lambda pair: pair[0]):
                visit(h, k, (), key=True)
                visit(h, child[k], path + (k,))
        else:
            raise HandoffError(f"Unsupported runtime data type at {path!r}: {type(child).__name__}")
    digest = hashlib.sha256(b"ziwago.trainer-handoff.data.v1\0")
    visit(digest, value, ())
    if seen_omissions != omitted:
        raise HandoffError("Not every declared module tensor exists in the exact runtime snapshot")
    return digest.hexdigest()



def runtime_source_sha256():
    """Conservative source identity, in addition to the serialized state.

    This pins Python package files, not CUDA kernels or OS libraries. Native
    acceptance still needs actual receiver hardware and genuine probes.
    """
    root = Path(__file__).resolve().parents[1]
    result = {}
    for path in sorted(root.rglob("*.py")):
        result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data_sha256(result)


_HARNESS_PREFIXES = (
    "v1_spec/",
    "v2_spec/",
    "evaluation/",
    "research/",
)
_HARNESS_EXACT = frozenset((
    "organism/performance_observatory.py",
    "organism/state_diagnostics.py",
    "core/plasticity_diagnostics.py",
    "core/reverberation_diagnostics.py",
    "cognition/language/representation_analyzer.py",
    "cognition/language/representation_ceiling.py",
))


def source_partition_manifest() -> dict[str, Any]:
    """Partition ``ziwago/*.py`` into physics/runtime core vs diagnostics/legacy harness.

    Read-only advisory identity: does NOT replace ``runtime_source_sha256()`` for
    strict anchor/release gates, so callers can tell whether a commit changed
    physical/learning/decoder code or only telemetry, diagnostics, or legacy specs.
    """
    root = Path(__file__).resolve().parents[1]
    core_map: dict[str, str] = {}
    harness_map: dict[str, str] = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if rel in _HARNESS_EXACT or rel.startswith(_HARNESS_PREFIXES):
            harness_map[rel] = digest
        else:
            core_map[rel] = digest
    full_map = {**core_map, **harness_map}
    return {
        "schema": "ziwago.source-partition.v1",
        "core_file_count": len(core_map),
        "harness_file_count": len(harness_map),
        "core_sha256": data_sha256(core_map),
        "harness_sha256": data_sha256(harness_map),
        "full_runtime_sha256": data_sha256(full_map),
        "core_files": tuple(core_map.keys()),
        "harness_files": tuple(harness_map.keys()),
    }


def physics_core_sha256() -> str:
    """Return the digest covering only non-diagnostic, non-legacy runtime modules."""
    return str(source_partition_manifest()["core_sha256"])

def _lookup(root, path):
    for key in path:
        root = root[key] if isinstance(root, (dict, tuple, list)) else getattr(root, key)
    return root


def _tick(core):
    value = getattr(core.chemistry, "tick", None)
    if type(value) is not int or value < 0:
        raise HandoffError("A live physical-clock boundary is required")
    return value


def _quiescent(core):
    if (getattr(core, "_evaluation_depth", 0) or
            getattr(core, "_knowledge_pack_warmup_active", False)):
        raise HandoffError("Handoff requires a quiescent original outside evaluation/warmup")
    # Forward credit is intentionally not serialized by the runtime. Never
    # overwrite a weight while an already-scored teaching event still owns it.
    from ziwago.cortex.spiking_language import _PREDICTIONS
    if core.spiking_language_loop in _PREDICTIONS:
        raise HandoffError("Consume outstanding SLL prediction credit at a tick boundary first")


def _module(core, slot_id):
    """Return owner tensors, exact runtime paths, and detached constraints."""
    if not isinstance(slot_id, str):
        raise HandoffError("Slot address must be explicit")
    owners, paths, constraints = {}, {}, {}
    if slot_id.startswith("cortex/"):
        match = re.fullmatch(r"cortex/(0|[1-9][0-9]*)", slot_id)
        if not match or int(match[1]) >= len(core.moe_cortex.columns):
            raise HandoffError("Unknown cortical zone")
        zone = int(match[1])
        column = core.moe_cortex.columns[zone]
        for name in ("w_ff", "w_fb", "w_rec"):
            synapse = getattr(column, name)
            low, high = map(float, synapse._slow_weight_bounds())
            owners[name] = synapse.w_slow
            paths[name] = ("moe_cortex", "state", "attributes", "columns", zone,
                           "attributes", name, "attributes", "w_slow")
            constraints[name] = {"kind": "cortical_slow", "mask": synapse.mask.detach().cpu().clone(),
                                 "mutable": synapse._mutable_weight_mask().detach().cpu().clone(),
                                 "low": low, "high": high}
        return "cortex", owners, paths, constraints
    if slot_id == "mesh":
        mesh = core.moe_cortex.synaptic_mesh
        for name in ("zone_connection_weights", "recurrent_connection_weights"):
            owners[name] = getattr(mesh, name)
            paths[name] = ("moe_cortex", "state", "attributes", "synaptic_mesh", "attributes", name)
            constraints[name] = {"kind": "mesh_weight", "support": (owners[name] > 0).detach().cpu().clone()}
        return "mesh", owners, paths, constraints
    if slot_id == "decoder_sll":
        loop = core.spiking_language_loop
        owners["w_projector"] = loop.w_projector
        paths["w_projector"] = ("spiking_language_loop", "w_projector")
        constraints["w_projector"] = {"kind": "projector", "token_ids": list(loop.token_ids),
                                      "architecture_id": loop.architecture_id}
        return "decoder_sll", owners, paths, constraints
    raise HandoffError(f"No live staged adapter for slot {slot_id!r}")


def _require_disjoint_owner_storage(owners):
    """Single-slot assignment needs independent physical write coordinates.

    Compare actual address spans, not Python tensor IDs or backing storage
    identity. Contiguous disjoint views of the same allocation are legal.
    Intersecting noncontiguous spans cannot establish independent writes and
    are rejected conservatively (not asserted to overlap at every element).
    This is metadata-only: no native tensor values are written.
    """
    spans = []
    for name, value in owners.items():
        if not value.numel():
            continue
        if (value.layout != torch.strided or any(s < 0 for s in value.stride())
                or torch._debug_has_internal_overlap(value) != 0):
            raise HandoffError(f"Cannot establish independent storage for module owner {name}")
        start = value.data_ptr()
        end = start + (1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride()))) * value.element_size()
        for other, device, low, high, contiguous in spans:
            if value.device == device and start < high and low < end:
                if value.is_contiguous() and contiguous:
                    raise HandoffError(f"Overlapping module owner storage: {other}, {name}")
                raise HandoffError(f"Cannot establish disjoint module owner storage: {other}, {name}")
        spans.append((name, value.device, start, end, value.is_contiguous()))


def _require_native_owner_storage(core):
    """Check all registered native trainable owner coordinates, metadata only.

    A single selected slot must not alias an unrelated registered slot.
    This is not a storage census of other runtime tensors or external views.
    Reduced protocol fixtures may expose no cortical owner inventory.
    """
    cortex = core.moe_cortex
    owners = {(f"cortex/{zone}", name): getattr(column, name).w_slow
              for zone, column in enumerate(getattr(cortex, "columns", ()))
              for name in ("w_ff", "w_fb", "w_rec")}
    mesh = cortex.synaptic_mesh
    owners.update({("mesh", name): getattr(mesh, name)
                   for name in ("zone_connection_weights", "recurrent_connection_weights")})
    owners[("decoder_sll", "w_projector")] = core.spiking_language_loop.w_projector
    _require_disjoint_owner_storage(owners)


def _runtime_digests(core, paths=None, *, owners=None):
    """Hash the actual live state, not a reconstruction from a seed.

    The caller must exclusively pause the organism; tensor versions and clock
    checks fail closed if a concurrent physical tick is observed. No full-size
    training copy is made by this digest routine.
    """
    before_tick = _tick(core)
    versions = {}
    state = core.export_runtime_state(reuse_tensors=True, versions=versions)
    if not isinstance(state, dict) or type(state.get("runtime_version")) is not int:
        raise HandoffError("Missing canonical runtime snapshot")
    if paths is not None:
        for name, path in paths.items():
            try:
                actual = _lookup(state, path)
            except (AttributeError, KeyError, TypeError, IndexError) as exc:
                raise HandoffError(f"Runtime adapter path {name} not present") from exc
            if owners is not None and data_sha256(actual) != data_sha256(owners[name]):
                raise HandoffError(f"Runtime snapshot does not contain this owner: {name}")
    full = data_sha256(state)
    other = data_sha256(state, omit_paths=paths.values()) if paths is not None else None
    if before_tick != _tick(core) or any(t._version != version for t, version in versions.values()):
        raise HandoffError("Organism advanced during the handoff fingerprint; pause and retry")
    return full, other, state["runtime_version"]


def _finite_number(value, name, *, minimum=None, maximum=None):
    if type(value) not in (int, float) or not math.isfinite(value) or \
            (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise HandoffError(f"Invalid {name}")
    return float(value)


def _case_ids(plan, key):
    ids = plan.get(key)
    if (not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not _ID.fullmatch(x) for x in ids)
            or len(ids) != len(set(ids))):
        raise HandoffError(f"Invalid or duplicate case IDs: {key}")
    return set(ids)


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get("format") != PLAN_FORMAT:
        raise HandoffError("Unknown acceptance plan")
    if not isinstance(plan.get("dataset_sha256"), str) or not _SHA.fullmatch(plan["dataset_sha256"]):
        raise HandoffError("A pinned evaluation dataset digest is required")
    fit = _case_ids(plan, "fit_case_ids")
    warm = _case_ids(plan, "warmup_case_ids")
    heldout = _case_ids(plan, "heldout_case_ids")
    retained = _case_ids(plan, "retention_case_ids")
    if not warm <= fit or fit & (heldout | retained) or heldout & retained:
        raise HandoffError("Fit/warmup, heldout and retention cases must have disjoint ownership")
    for key in ("settling_ticks", "stable_ticks"):
        if type(plan.get(key)) is not int or plan[key] < (1 if key == "stable_ticks" else 0):
            raise HandoffError(f"Invalid fixed physical tick budget: {key}")
    _finite_number(plan.get("min_heldout_score"), "heldout target", minimum=0, maximum=1)
    _finite_number(plan.get("max_case_retention_drop", 0), "per-case retention drop", minimum=0, maximum=1)
    if "max_warmup_to_pretrain_ratio" in plan:
        _finite_number(plan["max_warmup_to_pretrain_ratio"], "warmup cost ratio", minimum=0)
    zones = plan.get("zone_corridors")
    if not isinstance(zones, list) or not zones:
        raise HandoffError("All-zone active-rate corridors are required")
    for zone, corridor in enumerate(zones):
        if (not isinstance(corridor, dict) or type(corridor.get("zone")) is not int
                or corridor["zone"] != zone or type(corridor.get("samples")) is not int
                or corridor["samples"] <= 0):
            raise HandoffError("Every zone must have a nonempty trainer calibration corridor")
        low = _finite_number(corridor.get("min"), "zone min", minimum=0, maximum=1)
        _finite_number(corridor.get("max"), "zone max", minimum=low, maximum=1)
    # Optional stricter acceptance criteria, frozen into the plan digest.
    # Calibration sample count is not physical warmup exposure.
    if "min_active_ticks_per_zone" in plan:
        minimum = plan["min_active_ticks_per_zone"]
        minima = [minimum] * len(zones) if type(minimum) is int else minimum
        if (not isinstance(minima, list) or len(minima) != len(zones)
                or any(type(m) is not int or not 1 <= m <= plan["stable_ticks"] for m in minima)):
            raise HandoffError("Invalid predeclared minimum physical zone exposure")
    if "min_baseline_retention_score" in plan:
        _finite_number(plan["min_baseline_retention_score"], "baseline retention competence floor",
                       minimum=1e-12, maximum=1)
    norms = plan.get("feature_norm_corridors")
    if not isinstance(norms, dict) or not norms:
        raise HandoffError("Feature norm calibration corridors required")
    for name, interval in norms.items():
        if (not isinstance(name, str) or not _ID.fullmatch(name) or not isinstance(interval, dict)
                or type(interval.get("samples")) is not int or interval["samples"] <= 0):
            raise HandoffError("Invalid feature calibration corridor")
        low = _finite_number(interval.get("min"), "feature min", minimum=0)
        _finite_number(interval.get("max"), "feature max", minimum=low)
    return plan


def _rule(learning_rule_id, mode):
    if (not isinstance(learning_rule_id, str) or not _ID.fullmatch(learning_rule_id) or
            mode not in ("same_rule_local", "chemistry_gain_only") or
            (learning_rule_id != SAME_RULE_ID and mode != "chemistry_gain_only")):
        raise HandoffError("A different learning rule requires explicit chemistry_gain_only")


def _weights_valid(base, proposal, constraints, *, require_projector_normalization=True):
    if not isinstance(proposal, dict) or set(proposal) != set(base) or set(base) != set(constraints):
        raise HandoffError("Candidate must contain exactly the exported module tensor fields")
    for name, value in proposal.items():
        ref = base[name]
        if (not torch.is_tensor(value) or not torch.is_tensor(ref) or value.layout != torch.strided or
                ref.layout != torch.strided or value.shape != ref.shape or value.dtype != ref.dtype or
                not value.is_floating_point() or not torch.isfinite(value).all() or not torch.isfinite(ref).all()):
            raise HandoffError(f"Candidate {name} shape/dtype/finite contract failed")
        value, ref = value.detach().cpu(), ref.detach().cpu()
        c = constraints[name]
        if c["kind"] == "cortical_slow":
            mask, mutable = c["mask"], c["mutable"]
            if (mask.dtype != torch.bool or mutable.dtype != torch.bool or mask.shape != ref.shape or
                    mutable.shape != ref.shape or bool((mutable & ~mask).any()) or
                    not math.isfinite(c["low"]) or not math.isfinite(c["high"]) or c["low"] > c["high"] or
                    bool((value[~mask] != 0).any()) or not torch.equal(
                        value[mask & ~mutable].view(torch.uint8), ref[mask & ~mutable].view(torch.uint8)) or
                    bool(((value[mask] < c["low"]) | (value[mask] > c["high"])).any())):
                raise HandoffError(f"Candidate {name} violates original mask/protection/slow bounds")
        elif c["kind"] == "mesh_weight":
            support = c["support"]
            if (support.dtype != torch.bool or support.shape != ref.shape or
                    not torch.equal(value > 0, support) or bool(((value < 0) | (value > 1)).any())):
                raise HandoffError(f"Candidate {name} alters original Mesh edge support/bounds")
            sums = value.float().sum(dim=-1)
            expected = support.any(dim=-1).to(sums)
            if not torch.allclose(sums, expected, rtol=2e-4, atol=2e-5):
                raise HandoffError(f"Candidate {name} violates normalized Mesh row contract")
        elif c["kind"] == "projector":
            ids = c["token_ids"]
            if (value.ndim != 2 or not ids or len(ids) != value.shape[1] or
                    len(set(ids)) != len(ids) or any(type(t) is not int or t < 0 for t in ids)):
                raise HandoffError("Projector vocabulary is not the fixed original vocabulary")
            # Zero columns may already exist in historical native projectors,
            # and may acquire knowledge. A changed candidate must not erase a
            # previously nonzero column, or hide extinction below a threshold.
            support = value.ne(0).any(dim=0)
            if bool((ref.ne(0).any(dim=0) & ~support).any()):
                raise HandoffError("Projector candidate erases a nonzero original vocabulary column")
            norms = value.float().norm(dim=0)
            nonzero = norms[support]
            if require_projector_normalization and (not nonzero.numel() or not torch.allclose(nonzero, torch.ones_like(nonzero), rtol=2e-4, atol=2e-5)):
                raise HandoffError("Projector candidate must be nonempty and L2-normalized")
        else:
            raise HandoffError("Unknown fixed-module tensor adapter")


def _binding_slice(core):
    loop = core.spiking_language_loop
    return [128, 384] if (loop.architecture_id == "mesh-coincidence-v1-64x2-history"
                          and loop.d_features == 516) else None


def _topology(core):
    return {"columns": core.moe_cortex.n_columns,
            "neurons_per_column": core.moe_cortex.neurons_per_column}


def export_module(core, slot_id, plan):
    """Export only a detached training module + exact original state identity.

    Heldout/retention IDs and labels are intentionally not included; only a
    hash of the independently retained acceptance plan and available fit IDs.
    """
    validate_plan(plan)
    _quiescent(core)
    kind, owners, paths, constraints = _module(core, slot_id)
    _require_native_owner_storage(core)
    if len(plan["zone_corridors"]) != core.moe_cortex.n_columns:
        raise HandoffError("Calibration corridor does not cover the original topology")
    full, other, version = _runtime_digests(core, paths, owners=owners)
    weights = {k: v.detach().cpu().clone() for k, v in owners.items()}
    _weights_valid(weights, weights, constraints, require_projector_normalization=False)
    seed = getattr(core, "seed", None)
    tokenizer = getattr(core, "tokenizer_sha256", None)
    if type(seed) is not int or not isinstance(tokenizer, str) or not _SHA.fullmatch(tokenizer):
        raise HandoffError("Original runtime has no pinned seed/tokenizer identity")
    return {"format": EXPORT_FORMAT, "slot_id": slot_id, "slot_type": kind,
            "organism": {"seed": seed, "runtime_version": version, "physical_tick": _tick(core),
                         "tokenizer_sha256": tokenizer,
                         "runtime_sha256": full, "non_slot_state_sha256": other,
                         "runtime_source_sha256": runtime_source_sha256(),
                         "torch_version": str(torch.__version__),
                         "topology": _topology(core)},
            "acceptance_plan_sha256": data_sha256(plan), "fit_case_ids": list(plan["fit_case_ids"]),
            "role_vsa_sha": operator_sha256(),
            "binding_slice": _binding_slice(core),
            "norm_corridors": _owned_evidence({"zone_rates": plan["zone_corridors"], "features": plan["feature_norm_corridors"]}),
            "base_weights": weights, "constraints": constraints,
            "module_sha256": data_sha256({"base_weights": weights, "constraints": constraints})}


def validate_export(export):
    if not isinstance(export, dict) or export.get("format") != EXPORT_FORMAT:
        raise HandoffError("Not an exact-organism module export")
    state = export.get("organism", {})
    if not isinstance(state, dict) or any(not isinstance(state.get(k), str) or not _SHA.fullmatch(state[k])
            for k in ("runtime_sha256", "non_slot_state_sha256", "tokenizer_sha256", "runtime_source_sha256")):
        raise HandoffError("Missing exact original organism state fingerprint")
    if (not isinstance(export.get("acceptance_plan_sha256"), str) or not _SHA.fullmatch(export["acceptance_plan_sha256"]) or
            export.get("module_sha256") != data_sha256({"base_weights": export.get("base_weights"),
                                                        "constraints": export.get("constraints")})):
        raise HandoffError("Export module digest or acceptance-plan pin mismatch")
    _case_ids(export, "fit_case_ids")
    _weights_valid(export["base_weights"], export["base_weights"], export["constraints"], require_projector_normalization=False)
    return export


def make_candidate(export, proposal, *, learning_rule_id, live_refinement_mode, pretrain_seconds, training_case_ids):
    """No live assignment: make a method-neutral, exact-anchor candidate."""
    validate_export(export)
    _rule(learning_rule_id, live_refinement_mode)
    elapsed = _finite_number(pretrain_seconds, "pretrain duration", minimum=1e-9)
    declared = _case_ids({"ids": training_case_ids}, "ids")
    if not declared <= set(export["fit_case_ids"]):
        raise HandoffError("Candidate declares training cases outside allocated fit data")
    _weights_valid(export["base_weights"], proposal, export["constraints"])
    weights = {k: v.detach().cpu().clone() for k, v in proposal.items()}
    result = {"format": CANDIDATE_FORMAT, "slot_id": export["slot_id"], "slot_type": export["slot_type"],
            "source_export_sha256": data_sha256(export), "organism_runtime_sha256": export["organism"]["runtime_sha256"],
            "acceptance_plan_sha256": export["acceptance_plan_sha256"],
            "learning_rule_id": learning_rule_id, "live_learning_rule_id": SAME_RULE_ID,
            "live_refinement_mode": live_refinement_mode, "reported_pretrain_seconds": elapsed,
            "weights": weights, "payload_sha256": data_sha256(weights),
            "reported_training_case_ids": list(training_case_ids),
            "role_vsa_sha": export["role_vsa_sha"], "binding_slice": _owned_evidence(export["binding_slice"]),
            "norm_corridors": _owned_evidence(export["norm_corridors"]),
            "status": "CANDIDATE_ONLY_LIVE_GATES_NOT_RUN"}
    common = ("slot_id", "slot_type", "payload_sha256", "learning_rule_id", "live_learning_rule_id",
              "live_refinement_mode", "role_vsa_sha", "binding_slice", "norm_corridors")
    result["manifest"] = {**{k: _owned_evidence(result[k]) for k in common}, "schema_version": CANDIDATE_FORMAT}
    return result


def validate_candidate(export, candidate):
    validate_export(export)
    if (not isinstance(candidate, dict) or candidate.get("format") != CANDIDATE_FORMAT or
            candidate.get("status") != "CANDIDATE_ONLY_LIVE_GATES_NOT_RUN" or
            candidate.get("source_export_sha256") != data_sha256(export) or
            candidate.get("organism_runtime_sha256") != export["organism"]["runtime_sha256"] or
            candidate.get("acceptance_plan_sha256") != export["acceptance_plan_sha256"] or
            candidate.get("slot_id") != export["slot_id"] or candidate.get("slot_type") != export["slot_type"] or
            candidate.get("payload_sha256") != data_sha256(candidate.get("weights")) or
            candidate.get("live_learning_rule_id") != SAME_RULE_ID or
            any(data_sha256(candidate.get(k)) != data_sha256(export.get(k))
                for k in ("role_vsa_sha", "binding_slice", "norm_corridors"))):
        raise HandoffError("Candidate digest/anchor/rule binding mismatch")
    common = ("slot_id", "slot_type", "payload_sha256", "learning_rule_id", "live_learning_rule_id",
              "live_refinement_mode", "role_vsa_sha", "binding_slice", "norm_corridors")
    if data_sha256(candidate.get("manifest")) != data_sha256(
            {**{k: candidate.get(k) for k in common}, "schema_version": CANDIDATE_FORMAT}):
        raise HandoffError("Candidate common slot manifest contradicts its payload")
    _rule(candidate.get("learning_rule_id"), candidate.get("live_refinement_mode"))
    if not _case_ids(candidate, "reported_training_case_ids") <= set(export["fit_case_ids"]):
        raise HandoffError("Candidate training cases outside allocated fit data")
    _finite_number(candidate.get("reported_pretrain_seconds"), "pretrain duration", minimum=1e-9)
    _weights_valid(export["base_weights"], candidate["weights"], export["constraints"])
    return candidate


def verify_original(core, export, candidate):
    """Preflight the exact paused original or an exact disposable clone."""
    validate_candidate(export, candidate)
    _quiescent(core)
    kind, owners, paths, constraints = _module(core, export["slot_id"])
    _require_native_owner_storage(core)
    if kind != export["slot_type"] or data_sha256(constraints) != data_sha256(export["constraints"]):
        raise HandoffError("Receiver module geometry/configuration differs from the original")
    anchor = export["organism"]
    if (data_sha256(anchor.get("topology")) != data_sha256(_topology(core)) or
            data_sha256(export.get("binding_slice")) != data_sha256(_binding_slice(core))):
        raise HandoffError("Export topology/binding declaration differs from actual receiver")
    full, other, version = _runtime_digests(core, paths, owners=owners)
    if (full != anchor["runtime_sha256"] or other != anchor["non_slot_state_sha256"] or
            version != anchor["runtime_version"] or core.seed != anchor["seed"] or
            runtime_source_sha256() != anchor["runtime_source_sha256"] or
            str(torch.__version__) != anchor.get("torch_version") or
            operator_sha256() != export.get("role_vsa_sha") or
            core.tokenizer_sha256 != anchor["tokenizer_sha256"] or _tick(core) != anchor["physical_tick"] or
            data_sha256(owners) != data_sha256(export["base_weights"])):
        raise HandoffError("Receiver is not the exact paused original organism; candidate is stale")
    return owners, paths


def _staged_artifact_pins(export, candidate):
    return data_sha256(export), data_sha256(candidate)


def _staged_artifacts_match(export, candidate, pins):
    # A callback may replace a field with non-data, not just another valid
    # rehashed artifact. Treat an unhashable mutation as a closed gate.
    try:
        return _staged_artifact_pins(export, candidate) == pins
    except Exception:
        return False


def _check_staged_artifact_pins(export, candidate, pins):
    if not _staged_artifacts_match(export, candidate, pins):
        raise HandoffError("Export or candidate artifact changed during staged trial")


@contextmanager
def stage_module(core, export, candidate, *, disposable=False):
    """Only on a disposable same-state stage; restore original module on exit.

    This is a staged candidate, not an accepted live import. The caller must
    use rollback-safe read-only probes for any dynamic operations in the body.
    An unrelated state change fails final verification. Never run on an
    original that is continuing to live while an outside trainer works.
    """
    if disposable is not True:
        raise HandoffError("Explicit disposable same-state stage required; no live commit API")
    pins = _staged_artifact_pins(export, candidate)
    owners, paths = verify_original(core, export, candidate)
    _check_staged_artifact_pins(export, candidate, pins)
    # Pin rollback address and original identity independently of caller-owned
    # mutable dictionaries. Never choose the restore destination after yield.
    slot_id = export["slot_id"]
    original_full = export["organism"]["runtime_sha256"]
    original_other = export["organism"]["non_slot_state_sha256"]
    original_version = export["organism"]["runtime_version"]
    installed_payload = candidate["payload_sha256"]
    from ziwago.cortex.moe_cortex import _runtime_tensor_bytes_equal
    backup = {k: v.detach().cpu().clone() for k, v in owners.items()}
    staged = {k: value.to(device=owners[k].device).clone() for k, value in candidate["weights"].items()}
    try:
        with torch.no_grad():
            for key, tensor in owners.items():
                if not _runtime_tensor_bytes_equal(tensor, staged[key]):
                    tensor.copy_(staged[key])
        full, other, _ = _runtime_digests(core, paths, owners=owners)
        if (other != original_other or data_sha256(owners) != installed_payload):
            raise HandoffError("Staged install changed non-module runtime state or candidate bytes")
        _check_staged_artifact_pins(export, candidate, pins)
        yield {"status": "STAGED_ONLY", "runtime_sha256": full, "non_slot_state_sha256": other,
               "candidate_payload_sha256": installed_payload,
               "source_export_sha256": pins[0], "candidate_artifact_sha256": pins[1]}
    finally:
        # Probes are expected to restore their own state. Reacquire the live
        # owners after evaluation, which may have reconstructed tensor attrs.
        _, current, _, _ = _module(core, slot_id)
        with torch.no_grad():
            for key, tensor in current.items():
                original = backup[key].to(tensor)
                if not _runtime_tensor_bytes_equal(tensor, original):
                    tensor.copy_(original)
        if not _staged_artifacts_match(export, candidate, pins):
            # Do not verify against an altered caller manifest. Independently
            # prove that the *original* full and non-slot runtime bytes were
            # restored before reporting the provenance violation.
            full, other, version = _runtime_digests(core, paths, owners=current)
            if (full != original_full or other != original_other or
                    version != original_version or data_sha256(current) != data_sha256(backup)):
                raise HandoffError("Original stage state not restored after artifact drift")
            raise HandoffError("Export or candidate artifact changed during staged trial")
        verify_original(core, export, candidate)


def _owned_evidence(value):
    """Snapshot data-only evaluator evidence before a later step can mutate it."""
    if value is None or type(value) in (str, bytes, int, float, bool):
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, list):
        return [_owned_evidence(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_owned_evidence(v) for v in value)
    if isinstance(value, dict):
        return {k: _owned_evidence(v) for k, v in value.items()}
    raise HandoffError(f"Unsupported mutable evaluator evidence: {type(value).__name__}")


def _score_cases(core, case_ids, probe):
    """Independent evaluator owns labels. Reset dynamic state for every case."""
    report = {}
    for case_id in case_ids:
        start = _tick(core)
        with core.evaluation_context():
            # A callback may return a live view (or reusable report dict).
            # Capture before the evaluation transaction rolls back its owners.
            value = _owned_evidence(probe(core, case_id))
            observed_ticks = _tick(core) - start
        if _tick(core) != start:
            raise HandoffError("Read-only case evaluation failed to restore physical clock")
        if (not isinstance(value, dict) or type(value.get("eventful")) is not bool or
                "observed_output" not in value or observed_ticks < 1):
            raise HandoffError(f"No live case evidence for {case_id!r}")
        score = _finite_number(value.get("score"), "case score", minimum=0, maximum=1)
        report[case_id] = {"score": score, "eventful": value["eventful"],
                           "observed_output": value["observed_output"], "physical_ticks": observed_ticks}
    return report


def _probe_gates(baseline, candidate, plan):
    heldout = plan["heldout_case_ids"]
    retained = plan["retention_case_ids"]
    tolerance = float(plan.get("max_case_retention_drop", 0))
    heldout_score = sum(candidate[c]["score"] for c in heldout) / len(heldout)
    failures = [c for c in retained if candidate[c]["score"] + tolerance < baseline[c]["score"]]
    missing = [c for c in heldout + retained if not candidate[c]["eventful"]]
    # A silent baseline is unknown retention, not a gratuitous zero-score pass.
    baseline_missing = [c for c in retained if not baseline[c]["eventful"]]
    floor = plan.get("min_baseline_retention_score")
    unproven = [c for c in retained if not baseline[c]["eventful"] or baseline[c]["score"] <= 0]
    below_floor = [c for c in retained if baseline[c]["score"] < floor] if floor is not None else []
    return {"pass": heldout_score >= plan["min_heldout_score"] and not failures and not missing and not baseline_missing and not below_floor,
            "heldout_score": heldout_score, "heldout_total": len(heldout), "retention_total": len(retained),
            "retention_failures": failures, "candidate_missing_events": missing,
            "baseline_missing_retention_events": baseline_missing,
            "baseline_unproven_retention": unproven, "baseline_below_competence_floor": below_floor}


def _validate_corridor_row(row, plan, *, explicit_zone):
    """Validate complete per-row observation inventory, not caller semantics.

    Standalone corridor arithmetic supports legacy positional evidence (no
    zone field). Native trace admission always requires explicit integer IDs.
    """
    n = len(plan["zone_corridors"])
    if not isinstance(row, dict) or type(row.get("zones")) is not list or len(row["zones"]) != n:
        raise HandoffError("Missing all-zone physical tick evidence")
    for zone, z in enumerate(row["zones"]):
        if (not isinstance(z, dict) or type(z.get("active")) is not bool
                or ((explicit_zone or "zone" in z) and
                    (type(z.get("zone")) is not int or z["zone"] != zone))):
            raise HandoffError("Malformed/duplicate/wrong-order zone observation")
        rate = _finite_number(z.get("rate"), "zone spike rate", minimum=0, maximum=1)
        if not z["active"] and rate != 0:
            raise HandoffError("Inactive zone reported cached/nonzero spikes")
    norms = row.get("feature_norms")
    if not isinstance(norms, dict) or set(norms) != set(plan["feature_norm_corridors"]):
        raise HandoffError("Missing declared feature-norm observations")
    for name, value in norms.items():
        _finite_number(value, name, minimum=0)


def _validate_trace(core, plan, start, receipts, count):
    if (type(start) is not int or start < 0 or type(count) is not int or count < 0
            or not isinstance(receipts, list) or len(receipts) != count or _tick(core) != start + count):
        raise HandoffError("Warmup receipt length/physical clock disagrees with predeclared budget")
    # Keep historical observations independently owned across callbacks,
    # including a callback reusing a mutable row buffer for the next chunk.
    receipts = _owned_evidence(receipts)
    for i, row in enumerate(receipts, start + 1):
        if not isinstance(row, dict) or type(row.get("tick")) is not int or row["tick"] != i:
            raise HandoffError("Warmup tick receipt must be the current continuous physical tick")
        if type(row.get("case_id")) is not str or row["case_id"] not in plan["warmup_case_ids"]:
            raise HandoffError("Warmup used a non-training case")
        _validate_corridor_row(row, plan, explicit_zone=True)
        _finite_number(row.get("seconds"), "physical tick duration", minimum=0)
        # Phase is optional supplementary evidence, not an acceptance
        # requirement or a new training policy. Missing/None stays unknown.
        phase = row.get("chemistry_phase")
        if phase is not None:
            if type(phase) is not str or phase not in ("awake", "nrem", "rem"):
                raise HandoffError("Malformed physical chemistry phase observation")
            # The live end clock can corroborate only the last observation;
            # a pure report has no native phase owner. Intermediate phase
            # chronology is independent evaluator evidence, not attested.
            owner_phase = getattr(core.chemistry, "phase", None)
            if i == start + count and owner_phase is not None and phase != owner_phase:
                raise HandoffError("Warmup final chemistry phase disagrees with physical owner")
    return receipts


def _corridor_gate(ticks, plan):
    n = len(plan["zone_corridors"])
    active = [0] * n
    violations = []
    for row in ticks:
        _validate_corridor_row(row, plan, explicit_zone=False)
        for zone, observation in enumerate(row["zones"]):
            if observation["active"]:
                active[zone] += 1
                corridor = plan["zone_corridors"][zone]
                if not corridor["min"] <= observation["rate"] <= corridor["max"]:
                    violations.append({"tick": row["tick"], "zone": zone, "rate": observation["rate"]})
        for name, value in row["feature_norms"].items():
            interval = plan["feature_norm_corridors"][name]
            if not interval["min"] <= value <= interval["max"]:
                violations.append({"tick": row["tick"], "feature": name, "value": value})
    missing = [z for z, count in enumerate(active) if not count]
    minimum = plan.get("min_active_ticks_per_zone", 1)
    minima = [minimum] * n if type(minimum) is int else minimum
    if (not isinstance(minima, list) or len(minima) != n
            or any(type(m) is not int or m < 1 for m in minima)):
        raise HandoffError("Invalid minimum physical zone exposure")
    insufficient = [z for z, count in enumerate(active) if count < minima[z]]
    return {"pass": bool(ticks) and not insufficient and not violations, "active_samples_by_zone": active,
            "missing_zones": missing, "insufficient_exposure_zones": insufficient,
            "min_active_ticks_by_zone": list(minima), "violations": violations, "ticks": len(ticks)}


def run_staged_trial(core, export, candidate, plan, *, probe, advance_warmup, evaluation_dataset_sha256, disposable=False):
    """Run fixed, independent evaluator gates on a disposable exact-state stage.

    ``probe(core, case_id)`` must use the native live organism and return a
    bounded evaluator score, event availability and raw observed output. It
    is invoked under the runtime's existing rollback read-only evaluation.
    ``advance_warmup(core, training_case_ids, count)`` receives ONLY predeclared
    training inputs, runs exactly count real physical ticks and returns fresh
    all-zone/feature traces. It runs *without learning* under the existing
    evaluation guard even for same-rule candidates, never a new physics path.
    The guard rolls the physical trajectory back on exit. Therefore this can
    establish staged acceptance at prescribed boundaries, not commit or prove
    continued live learning. Callbacks are trusted independent evaluator code,
    not trainer-provided aggregate scores or a cryptographically attested run.
    """
    if disposable is not True:
        raise HandoffError("Explicit disposable same-state stage required")
    source_plan = plan
    plan = _owned_evidence(plan)
    validate_plan(plan)
    pinned_plan_sha = export.get("acceptance_plan_sha256")
    if data_sha256(plan) != pinned_plan_sha:
        raise HandoffError("Acceptance plan changed after module export")
    # These exported fields duplicate a subset of the independently pinned
    # plan. A recomputed candidate digest is not evidence that the duplicates
    # came from that plan (e.g. heldout IDs declared as training data).
    if (data_sha256(export.get("fit_case_ids")) != data_sha256(plan["fit_case_ids"]) or
            data_sha256(export.get("norm_corridors")) != data_sha256({
                "zone_rates": plan["zone_corridors"], "features": plan["feature_norm_corridors"]})):
        raise HandoffError("Export fit/corridor declaration differs from the independently pinned plan")
    artifact_pins = _staged_artifact_pins(export, candidate)
    def check_plan_pin():
        if data_sha256(source_plan) != pinned_plan_sha:
            raise HandoffError("Acceptance plan changed during staged trial")
        _check_staged_artifact_pins(export, candidate, artifact_pins)
    def pinned_probe(owner, case_id):
        value = probe(owner, case_id)
        check_plan_pin()
        return value
    if evaluation_dataset_sha256 != plan["dataset_sha256"]:
        raise HandoffError("Independent evaluation dataset digest differs from the frozen plan")
    if len(plan["zone_corridors"]) != core.moe_cortex.n_columns:
        raise HandoffError("Acceptance plan misses original zones")
    verify_original(core, export, candidate)
    check_plan_pin()
    report_pretrain_seconds = float(candidate["reported_pretrain_seconds"])
    report_original_runtime_sha = export["organism"]["runtime_sha256"]
    cases = plan["heldout_case_ids"] + plan["retention_case_ids"]
    started = time.perf_counter()
    baseline = _score_cases(core, cases, pinned_probe)
    check_plan_pin()
    verify_original(core, export, candidate)
    with stage_module(core, export, candidate, disposable=True) as staged:
        scores0 = _score_cases(core, cases, pinned_probe)
        with core.evaluation_context():
            offset = _tick(core)
            n = plan["settling_ticks"]
            # Neither callback can select its own evaluation/warmup duration.
            warm_started = time.perf_counter()
            raw1 = advance_warmup(core, tuple(plan["warmup_case_ids"]), n) if n else []
            warm_wall1 = time.perf_counter() - warm_started if n else 0.0
            # The integrity check is evaluator overhead, not physical warmup
            # cost. Reject a changed artifact before examining returned rows.
            check_plan_pin()
            ticks1 = _validate_trace(core, plan, offset, raw1, n)
            scores1 = _score_cases(core, cases, pinned_probe) if n else scores0
            n_stable = plan["stable_ticks"]
            warm_started = time.perf_counter()
            raw2 = advance_warmup(core, tuple(plan["warmup_case_ids"]), n_stable)
            warm_wall2 = time.perf_counter() - warm_started
            check_plan_pin()
            ticks2 = _validate_trace(core, plan, offset + n, raw2, n_stable)
            scores2 = _score_cases(core, cases, pinned_probe)
        # Evaluation restored the installed candidate, not an evolved warmup.
        gates = [_probe_gates(baseline, scores, plan) for scores in (scores0, scores1, scores2)]
        all_corridor = _corridor_gate(ticks1 + ticks2, plan)
        suffix_corridor = _corridor_gate(ticks2, plan)
        x = (0 if all(g["pass"] for g in gates) and all_corridor["pass"] else
             n if n > 0 and gates[1]["pass"] and gates[2]["pass"] and suffix_corridor["pass"] else None)
        tick_only_cost = None if x is None else sum(float(t["seconds"]) for t in (ticks1 + ticks2)[:x])
        check_plan_pin()
        pretrain = report_pretrain_seconds
        ratio = None if tick_only_cost is None else tick_only_cost / pretrain
        wall_cost = None if x is None else 0.0 if x == 0 else warm_wall1
        wall_ratio = None if wall_cost is None else wall_cost / pretrain
        cost_pass = x is not None and ("max_warmup_to_pretrain_ratio" not in plan or
            wall_ratio <= plan["max_warmup_to_pretrain_ratio"])
        result = {"status": "PASS_STAGED_GATES" if x is not None and cost_pass else "REJECTED_STAGED_GATES",
                  "organism_runtime_sha256": report_original_runtime_sha,
                  "candidate_payload_sha256": staged["candidate_payload_sha256"],
                  "source_export_sha256": artifact_pins[0],
                  "candidate_artifact_sha256": artifact_pins[1],
                  "acceptance_plan_sha256": pinned_plan_sha,
                  "stage": staged, "baseline": baseline, "candidate_endpoints": [scores0, scores1, scores2],
                  "endpoint_physical_tick_offsets": [0, n, n + n_stable],
                  "endpoint_gates": gates, "all_tick_corridors": all_corridor, "stable_suffix_corridors": suffix_corridor,
                  "x_ticks": x, "minimum_between_endpoints_not_established": x not in (None, 0),
                  "tick_cost_through_x_seconds": tick_only_cost, "reported_pretrain_seconds": pretrain,
                  "reported_tick_only_warmup_cost_ratio": ratio,
                  "measured_warmup_wall_seconds_through_x": wall_cost,
                  "measured_warmup_wall_cost_ratio_to_reported_pretrain": wall_ratio,
                  "measured_total_warmup_wall_seconds": warm_wall1 + warm_wall2, "cost_gate_pass": cost_pass,
                  "warmup_trace": ticks1 + ticks2, "learning_during_trial": False,
                  "scope": "fixed endpoint live score gates + reported continuous all-zone/feature corridor, staged only; no live commit",
                  "assimilation_claimed": False, "online_continuation_tested": False}
    check_plan_pin()
    result["original_stage_state_restored"] = True  # stage_module verifies exact full digest on exit
    result["total_trial_wall_seconds"] = time.perf_counter() - started
    return result
