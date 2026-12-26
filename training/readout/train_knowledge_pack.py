#!/usr/bin/env python3
"""Compile an external batch of authentic SLL features into a live checkpoint.

This trainer deliberately does not fabricate cortical features.  Input feature
files must be captured from the exact 16x1024 CoincidenceLanguageLoop route and
must pin both the base checkpoint and the role-VSA operator digest.  Training
uses SLL.learn_batch on [B,L,516] features; the emitted file is a normal
self-contained Ziwago checkpoint plus a checked knowledge-pack manifest.

For a protected full-organism run, invoke this script through
tools/limited_run.py.  The readout batch path has no environment stepping,
sleep simulation, or per-token refractory dwell.  It does not claim that
columns or Mesh were batch-trained: their exact source checkpoint state is
carried into the package for direct live continuation.
"""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import numpy as np
import torch

FEATURE_FORMAT = "ziwago.role-vsa-sll-features.v1"
PACK_FORMAT = "ziwago.knowledge-pack.v1"
FEATURE_DIM = 516
VSA_DIM = 2048
TOPOLOGY = {"columns": 16, "neurons_per_column": 1024}
FEATURE_LAYOUT = {
    "afferent": [0, 64],
    "history": [64, 128],
    "binding": [128, 384],
    "population": [384, 512],
    "rate": [512, 516],
}
LIVE_CUDA_REFERENCE_MS_PER_POSITION = 2695.9
LIVE_CPU_REFERENCE_MS_PER_POSITION = 6533.0
PINNED_MASTER_CHECKPOINT_SHA256 = (
    "cb97c8691869af0655b144bf56e904bfb6cae78d8f8eb2213b282441d76592e0")


class ContractError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    digest.update(str((tuple(value.shape), str(value.dtype))).encode("ascii"))
    # NumPy exposes CPU tensor storage through a zero-copy view; no second
    # checkpoint-sized byte buffer is allocated here.
    digest.update(memoryview(value.numpy()))
    return digest.hexdigest()


def process_rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def process_peak_working_set_bytes() -> int | None:
    """Windows process high-water RSS, distinct from Job Object commit peak."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    except Exception:
        return None


def _finite_tensor(name: str, value: Any, shape: tuple[int, ...]) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
        raise ContractError(f"{name} must be a tensor with shape {shape}")
    if not value.dtype.is_floating_point and name == "features":
        raise ContractError("features must use a floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ContractError(f"{name} contains non-finite values")
    return value


def load_feature_data(path: Path, base_checkpoint_sha: str,
                      role_sha: str) -> dict[str, Any]:
    data = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != FEATURE_FORMAT:
        raise ContractError(f"feature data must use format {FEATURE_FORMAT!r}")
    if data.get("topology") != TOPOLOGY or data.get("d_vsa") != VSA_DIM:
        raise ContractError("feature-data topology/VSA dimension does not match 16x1024 / 2048")
    if data.get("d_features") != FEATURE_DIM or data.get("feature_layout") != FEATURE_LAYOUT:
        raise ContractError("feature-data layout does not match the 516-D SLL contract")
    if data.get("role_operator_sha256") != role_sha:
        raise ContractError("feature-data role operator SHA-256 differs from live role_vsa.py")
    role_source_sha = sha256_file(ROOT / "ziwago" / "cognition" / "language" / "role_vsa.py")
    if data.get("role_vsa_source_sha256") != role_source_sha:
        raise ContractError("feature-data role_vsa.py source SHA-256 differs from this tree")
    if data.get("base_checkpoint_sha256") != base_checkpoint_sha:
        raise ContractError("feature data was not pinned to the supplied base checkpoint")
    if data.get("sll_architecture_id") != "mesh-coincidence-v1-64x2-history":
        raise ContractError("feature data does not pin the expected Coincidence SLL architecture")
    if data.get("use_ngrams") is not False or data.get("use_manual_domain_bias") is not False:
        raise ContractError("feature data must declare n-grams and manual domain bias OFF")
    if data.get("ca3_write_during_capture") is not False:
        raise ContractError("feature data must declare CA3 writes OFF during capture")
    policy = data.get("capture_synapse_policy")
    if (not isinstance(policy, dict) or policy.get("instances") != 48
            or float(policy.get("eligibility_threshold", -1.0)) != 0.15
            or policy.get("hetero_ltd_suppress_inactive_pre") is not True
            or policy.get("global_USSynapseCfg_default_changed") is not False):
        raise ContractError("capture did not pin the requested 48 per-instance synapse policy")
    if data.get("capture_learning") is not False or data.get("capture_sleep") is not False:
        raise ContractError("capture data must prove training and sleep were OFF")
    if data.get("role_trace_route") != "SLL binding block gated by post-Mesh support; no feature/logit bypass":
        raise ContractError("capture role trace route is not the accepted Mesh-gated SLL binding path")

    features = data.get("features")
    targets = data.get("target_ids")
    foils = data.get("foil_ids")
    if not isinstance(features, torch.Tensor) or features.ndim != 3 or features.shape[2] != FEATURE_DIM:
        raise ContractError("features must have shape [B,L,516]")
    batch, length, _ = features.shape
    shape = (int(batch), int(length))
    _finite_tensor("features", features, tuple(features.shape))
    for name, value in (("target_ids", targets), ("foil_ids", foils)):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ContractError(f"{name} must have shape {shape}")
        if value.dtype.is_floating_point and not bool(torch.equal(value, value.round())):
            raise ContractError(f"{name} must contain integer token IDs")
        if bool(((value < 0) | (value > 50256)).any()):
            raise ContractError(f"{name} contains token IDs outside the project BPE vocabulary")
    examples = data.get("examples")
    if not isinstance(examples, list) or len(examples) != int(batch * length):
        raise ContractError("examples must describe each flattened feature position")
    allowed_splits = {"gate1", "train16", "heldout8", "new16", "extra_fact"}
    allowed_branches = {"shift_on", "shift_off", "role_reversed"}
    for index, row in enumerate(examples):
        if not isinstance(row, dict) or row.get("split") not in allowed_splits:
            raise ContractError(f"example {index} has an invalid split description")
        if row.get("split") != "gate1" and row.get("branch") not in allowed_branches:
            raise ContractError(f"example {index} has an invalid branch description")
        if row.get("split") != "gate1" and not all(
                isinstance(row.get(key), str) for key in ("pair", "prompt", "answer", "foil")):
            raise ContractError(f"example {index} is missing prompt/answer/foil provenance")
        if int(targets.reshape(-1)[index]) != int(row.get("target_id", -1)):
            raise ContractError(f"example {index} target ID disagrees with tensor data")
        if int(foils.reshape(-1)[index]) != int(row.get("foil_id", -1)):
            raise ContractError(f"example {index} foil ID disagrees with tensor data")
    spikes = data.get("zonal_spike_counts")
    opportunities = data.get("zonal_spike_opportunities")
    for name, value in (("zonal_spike_counts", spikes),
                        ("zonal_spike_opportunities", opportunities)):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ContractError(f"{name} must carry measured per-example values with shape {shape}")
        if not bool(torch.isfinite(value.float()).all()) or bool((value < 0).any()):
            raise ContractError(f"{name} must be finite and nonnegative")
    if bool((opportunities <= 0).any()) or bool((spikes > opportunities).any()):
        raise ContractError("invalid measured spike opportunities")
    if not any(row.get("split") == "train16" and row.get("branch") == "shift_on"
               for row in examples):
        raise ContractError("feature data contains no shift_on train16 examples")
    required_eval = {
        ("heldout8", branch) for branch in allowed_branches
    } | {
        ("new16", branch) for branch in allowed_branches
    }
    present_eval = {(row.get("split"), row.get("branch")) for row in examples}
    if not required_eval.issubset(present_eval):
        missing = sorted(required_eval - present_eval)
        raise ContractError(f"missing held-out branch captures: {missing}")
    counts = {}
    for row in examples:
        key = (row.get("split"), row.get("branch"))
        counts[key] = counts.get(key, 0) + 1
    expected_counts = {("gate1", None): 2, ("train16", "shift_on"): 16,
                       ("extra_fact", "shift_on"): 1}
    expected_counts.update({("heldout8", branch): 8 for branch in allowed_branches})
    expected_counts.update({("new16", branch): 16 for branch in allowed_branches})
    if counts != expected_counts:
        raise ContractError(f"feature split counts differ from the fixed gates: {counts}")
    data["features"] = features.float().contiguous()
    data["target_ids"] = targets.long().contiguous()
    data["foil_ids"] = foils.long().contiguous()
    data["zonal_spike_counts"] = spikes.float().contiguous()
    data["zonal_spike_opportunities"] = opportunities.float().contiguous()
    return data


def feature_norm_corridors(features: torch.Tensor) -> dict[str, dict[str, float]]:
    blocks = {
        name: features[..., start:end].float().norm(dim=-1).reshape(-1)
        for name, (start, end) in FEATURE_LAYOUT.items()
    }
    result = {}
    for name, values in blocks.items():
        result[name] = {"min": float(values.min()), "median": float(values.median()),
                        "max": float(values.max())}
    total = features.float().norm(dim=-1).reshape(-1)
    result["feature_516"] = {"min": float(total.min()), "median": float(total.median()),
                             "max": float(total.max())}
    return result


def normalize_projector(loop) -> dict[str, float | int]:
    weights = loop.w_projector
    norms = weights.norm(dim=0, keepdim=True)
    nonzero = norms.squeeze(0) > 1e-12
    weights.div_(norms.clamp_min(1e-12))
    values = weights.norm(dim=0)[nonzero]
    return {"columns": int(weights.shape[1]), "nonzero_columns": int(nonzero.sum()),
            "norm_min": float(values.min()) if values.numel() else 0.0,
            "norm_max": float(values.max()) if values.numel() else 0.0}


def freeze_fingerprint(core) -> str:
    digest = hashlib.sha256()
    tensors = []
    mesh = core.moe_cortex.synaptic_mesh
    tensors.extend(("mesh.zone", mesh.zone_connection_weights,
                    "mesh.recurrent", mesh.recurrent_connection_weights))
    for zone, column in enumerate(core.moe_cortex.columns):
        for name in ("w_ff", "w_fb", "w_rec"):
            synapse = getattr(column, name)
            tensors.extend((f"{zone}.{name}.fast", synapse.w_fast,
                            f"{zone}.{name}.slow", synapse.w_slow))
        for name in ("w_syn", "alpha", "w_apical_gate"):
            tensors.extend((f"{zone}.dendrite.{name}", getattr(column.dendrite, name)))
    for index in range(0, len(tensors), 2):
        name, tensor = tensors[index], tensors[index + 1]
        digest.update(str(name).encode("ascii"))
        digest.update(bytes.fromhex(tensor_sha256(tensor)))
    return digest.hexdigest()


def warmup_frozen_fingerprint(core) -> str:
    """Fingerprint receivers that freeze_internal_warmup promises not to learn."""
    digest = hashlib.sha256()
    loop = core.spiking_language_loop
    tensors = [("sll.projector", loop.w_projector),
               ("sll.mesh_vector_encoder", loop.mesh_vector_encoder),
               ("sll.temporal_encoder", loop.temporal_encoder)]
    router = getattr(core.moe_cortex, "w_router", None)
    if isinstance(router, torch.Tensor):
        tensors.append(("moe.router", router))
    for zone, column in enumerate(core.moe_cortex.columns):
        for name in ("w_ff", "w_fb", "w_rec"):
            synapse = getattr(column, name)
            tensors.extend(((f"{zone}.{name}.fast", synapse.w_fast),
                            (f"{zone}.{name}.slow", synapse.w_slow)))
        for name in ("w_sst_in",):
            value = getattr(column, name, None)
            if isinstance(value, torch.Tensor):
                tensors.append((f"{zone}.{name}", value))
        for name in ("w_syn", "alpha"):
            value = getattr(column.dendrite, name, None)
            if isinstance(value, torch.Tensor):
                tensors.append((f"{zone}.dendrite.{name}", value))
    for name, tensor in tensors:
        digest.update(name.encode("ascii"))
        digest.update(bytes.fromhex(tensor_sha256(tensor)))
    return digest.hexdigest()


def evaluate_rows(loop, data: dict[str, Any], split: str,
                  branch: str | None = None) -> dict[str, Any]:
    examples = data["examples"]
    flat_features = data["features"].reshape(-1, FEATURE_DIM)
    flat_targets = data["target_ids"].reshape(-1)
    flat_foils = data["foil_ids"].reshape(-1)
    selected = [(i, row) for i, row in enumerate(examples)
                if row.get("split") == split and (branch is None or row.get("branch") == branch)]
    if not selected:
        return {"correct": 0, "partner_selected": 0, "total": 0, "per_pair": []}
    weights = loop.w_projector
    predictions = []
    for index, row in selected:
        feature = flat_features[index].to(loop.last_features)
        read = loop.decoder_input(feature)
        logits = read.to(weights) @ weights
        # First-token evaluation always masks EOS; this is a position rule,
        # not a vocabulary restriction or an extra language head.
        if 50256 in loop.token_to_col:
            logits[loop.token_to_col[50256]] = -torch.inf
        predicted_id = int(loop.token_ids[int(logits.argmax())])
        target = int(flat_targets[index])
        foil = int(flat_foils[index])
        predictions.append({"pair": row.get("pair", f"{split}_{index}"),
                            "prompt": row.get("prompt"),
                            "answer": row.get("answer"),
                            "foil": row.get("foil"),
                            "predicted_id": predicted_id,
                            "target_correct": predicted_id == target,
                            "partner_selected": predicted_id == foil})
    return {"correct": sum(bool(row["target_correct"]) for row in predictions),
            "partner_selected": sum(bool(row["partner_selected"]) for row in predictions),
            "total": len(predictions), "per_pair": predictions}


def build_core(root: Path, seed: int):
    import mesh_voice
    if Path(mesh_voice.ROOT).resolve() != Path(root).resolve():
        raise ContractError("--root must resolve to the project tree that owns this trainer")
    cfg = {"seed": int(seed), "columns": 16, "width": 1024,
           "representation": "coincidence", "first_event": False,
           "recovery": 0, "address": "bpe"}
    core = mesh_voice.build(cfg)
    core.use_ngrams = False
    core.moe_cortex.use_manual_domain_bias = False
    core.spiking_language_loop.router_credit_enabled = False
    if int(core.moe_cortex.n_columns) != 16 or int(core.moe_cortex.neurons_per_column) != 1024:
        raise ContractError("runtime builder did not construct a 16x1024 organism")
    if int(core.spiking_language_loop.d_features) != FEATURE_DIM:
        raise ContractError("runtime builder did not construct the 516-D SLL")
    return core


NEW_NAME_PAIRS = (
    ("Morgan", "Natalie"), ("Oscar", "Piper"), ("Quincy", "Rachel"),
    ("Samuel", "Tessa"), ("Uma", "Victor"), ("Wendy", "Xavier"),
    ("Yara", "Zachary"), ("Adrian", "Bianca"),
)


def _capture_rows(root: Path) -> list[dict[str, Any]]:
    source_path = root / "tools" / "voice_role_crossed.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    rows.extend([
        {"split": "gate1", "pair": "gate1_alice_bob", "branch": None,
         "prompt": "Today Alice gave Bob a book. Who received the book?",
         "answer": "Bob.", "foil": "Alice."},
        {"split": "gate1", "pair": "gate1_bob_alice", "branch": None,
         "prompt": "Today Bob gave Alice a book. Who received the book?",
         "answer": "Alice.", "foil": "Bob."},
    ])
    for source_split, target_split in (("train", "train16"), ("heldout", "heldout8")):
        matched = [row for row in source if row.get("split") == source_split]
        expected = 16 if target_split == "train16" else 8
        if len(matched) != expected:
            raise ContractError(f"{source_path} has {len(matched)} {source_split} rows; expected {expected}")
        for item in matched:
            rows.append({**item, "split": target_split, "branch": "shift_on"})
            if target_split == "heldout8":
                rows.append({**item, "split": target_split, "branch": "shift_off"})
                rows.append({**item, "split": target_split, "branch": "role_reversed"})
    for pair_index, (agent, recipient) in enumerate(NEW_NAME_PAIRS):
        pair_rows = [
            {"split": "new16", "pair": f"new_{pair_index:02d}_received",
             "prompt": f"Today {agent} gave {recipient} a book. Who received the book?",
             "answer": f"{recipient}.", "foil": f"{agent}."},
            {"split": "new16", "pair": f"new_{pair_index:02d}_gave",
             "prompt": f"Today {agent} gave {recipient} a book. Who gave the book?",
             "answer": f"{agent}.", "foil": f"{recipient}."},
        ]
        for item in pair_rows:
            for branch in ("shift_on", "shift_off", "role_reversed"):
                rows.append({**item, "branch": branch})
    rows.append({"split": "extra_fact", "branch": "shift_on", "pair": "extra_fact_carmen_derek",
                 "prompt": "Today Carmen gave Derek a book. Who received the book?",
                 "answer": "Derek.", "foil": "Carmen."})
    return rows


def _parse_role_scene(prompt: str) -> tuple[dict[str, str], str]:
    sentence = prompt.split("?", 1)[0].strip()
    match = re.search(r"(?:Today\s+)?([A-Za-z]+)\s+gave\s+([A-Za-z]+)\s+a\s+([A-Za-z]+)\.?",
                      sentence, re.IGNORECASE)
    if not match:
        raise ContractError(f"capture prompt does not match the fixed role scene: {prompt!r}")
    agent, recipient, object_name = match.groups()
    lower = prompt.lower()
    if "who received" in lower:
        question_role = "RECIPIENT"
    elif "who gave" in lower:
        question_role = "AGENT"
    else:
        raise ContractError(f"capture prompt has no supported role question: {prompt!r}")
    return {"AGENT": agent, "ACTION": "gave", "RECIPIENT": recipient,
            "OBJECT": object_name}, question_role


def _role_trace_for(core, prompt: str, branch: str) -> torch.Tensor | None:
    if branch == "shift_off":
        return None
    from ziwago.cognition.language import role_vsa
    scene, question_role = _parse_role_scene(prompt)
    if branch == "role_reversed":
        question_role = "AGENT" if question_role == "RECIPIENT" else "RECIPIENT"
    codes = {}
    for role, value in scene.items():
        ids = core.encode_text(value)
        if not ids:
            raise ContractError(f"empty BPE role code for {role}={value!r}")
        token_codes = [core.vsa_encoder.encode_token_id(int(token_id)).detach().float()
                       for token_id in ids]
        codes[role] = torch.stack(token_codes).amax(dim=0)
    trace = role_vsa.role_trace(codes, question_role)
    trace_nnz = int(torch.count_nonzero(trace))
    if tuple(trace.shape) not in {(VSA_DIM,), (8, 256)} or trace_nnz != 40:
        raise ContractError(
            f"role-VSA trace has shape={tuple(trace.shape)} nnz={trace_nnz}; expected 2048-D/40-bin")
    return trace.reshape(8, 256).detach()


def _prepare_live_query(core, prompt: str) -> torch.Tensor:
    raw = core.compute_stimulus_vec64(core.encode_text(prompt))
    q, poles, _ = core._prepare_language_query(
        prompt, raw, fast=True, query_preparation_mode="native",
        role_filler_bindings=core.role_filler_binder.extract_slot_bindings(prompt),
        hippocampal_learning_override=False)
    core.son_column.reset_for_new_stimulus(q, initial_epistemic_drive=1.0)
    return core._decoder_query(q, poles)


def _capture(args) -> dict[str, Any]:
    import faulthandler
    faulthandler.enable()
    root = Path(args.root).resolve()
    feature_path = Path(args.out).resolve()
    if feature_path.exists():
        raise ContractError(f"refusing to overwrite capture output: {feature_path}")
    row_path = feature_path.with_suffix(".rows.npy")
    progress_path = feature_path.with_suffix(".progress.jsonl")
    if row_path.exists():
        raise ContractError(f"refusing to overwrite streaming capture rows: {row_path}")
    source_checkpoint = Path(args.base_checkpoint).resolve() if args.base_checkpoint else None
    fresh_checkpoint = Path(args.create_base_checkpoint).resolve() if args.create_base_checkpoint else None
    if (source_checkpoint is None) == (fresh_checkpoint is None):
        raise ContractError("provide exactly one of --base-checkpoint or --create-base-checkpoint")
    if source_checkpoint is not None and not source_checkpoint.is_file():
        raise ContractError(f"base checkpoint does not exist: {source_checkpoint}")
    if fresh_checkpoint is not None and fresh_checkpoint.exists():
        raise ContractError(f"refusing to overwrite fresh base checkpoint: {fresh_checkpoint}")
    source_sha = sha256_file(source_checkpoint) if source_checkpoint is not None else None
    trusted_master_sha = (PINNED_MASTER_CHECKPOINT_SHA256
                          if source_sha == PINNED_MASTER_CHECKPOINT_SHA256 else None)
    from ziwago.cognition.language.role_vsa import operator_manifest, operator_sha256
    role_sha = operator_sha256()
    rows = _capture_rows(root)
    def mark_progress(stage: str, **details: Any) -> None:
        record = {"stage": stage, "rss_bytes": process_rss_bytes(), **details}
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    mark_progress("core_build_start", row_count=len(rows))
    core = build_core(root, args.seed)
    mark_progress("core_build_complete")
    # Read checkpoint tensors through mmap, then copy them into the organism's
    # ordinary owners.  Source mapping is released by load_self_contained_checkpoint
    # before the first live forward.
    use_checkpoint_mmap = True
    checkpoint_load = {"mmap_requested": use_checkpoint_mmap,
                       "mmap_disabled_reason": None,
                       "mmap_used": False,
                       "rss_before_load_bytes": process_rss_bytes()}
    if source_checkpoint is not None:
        mark_progress("checkpoint_load_start", checkpoint=str(source_checkpoint))
        load_receipt = core.load_self_contained_checkpoint(
            source_checkpoint, mmap=use_checkpoint_mmap,
            progress_callback=lambda stage, **details: mark_progress(
                f"checkpoint_{stage}", **details),
            transactional=False, adopt_checkpoint_tensors=False,
            trusted_sha256=trusted_master_sha)
        gc.collect()
        checkpoint_load.update({"mmap_used": bool(load_receipt.get("checkpoint_mmap_used")),
                                "load_receipt": load_receipt,
                                "rss_after_payload_release_bytes": process_rss_bytes()})
        mark_progress("checkpoint_load_complete",
                      mmap_used=checkpoint_load["mmap_used"])
        base_sha = source_sha
        base_path = source_checkpoint
    else:
        base_path = fresh_checkpoint
    core.use_ngrams = False
    core.moe_cortex.use_manual_domain_bias = False
    loop = core.spiking_language_loop
    loop.router_credit_enabled = False
    configured = configure_instance_synapses(core)
    mark_progress("capture_synapses_configured", count=configured)
    if loop.architecture_id != "mesh-coincidence-v1-64x2-history" or loop.d_features != FEATURE_DIM:
        raise ContractError("capture requires the exact 516-D Coincidence SLL")
    preregister = []
    for row in rows:
        if row["split"] in {"gate1", "train16", "heldout8"}:
            preregister.extend((int(core.encode_text(row["answer"])[0]),
                                int(core.encode_text(row["foil"])[0])))
    loop.ensure_tokens(preregister)
    mark_progress("capture_vocab_preregistered", token_count=len(preregister))
    if fresh_checkpoint is not None:
        base_path.parent.mkdir(parents=True, exist_ok=True)
        core.save_self_contained_checkpoint(
            base_path, extra_metadata={"knowledge_pack_base": {
                "source": "fresh_16x1024_organism", "role_operator_sha256": role_sha,
                "capture_vocabulary_ids": sorted(set(preregister))}},
            use_fp16=False, reuse_tensors=True)
        base_sha = sha256_file(base_path)
    else:
        base_sha = sha256_file(base_path)
    loop = core.spiking_language_loop
    unseen_ids = sorted({int(core.encode_text(row["answer"])[0]) for row in rows
                         if row["split"] == "new16"})
    unseen_ids += sorted({int(core.encode_text(row["foil"])[0]) for row in rows
                          if row["split"] == "new16"})
    if set(unseen_ids).intersection(loop.token_ids):
        raise ContractError("new16 target/foil token IDs are already in the base vocabulary")
    before_w = tensor_sha256(loop.w_projector)
    before_frozen = freeze_fingerprint(core)
    mark_progress("capture_fingerprints_complete")
    feature_rows = np.lib.format.open_memmap(
        row_path, mode="w+", dtype=np.float32, shape=(len(rows), FEATURE_DIM))
    targets = torch.empty(len(rows), dtype=torch.long)
    foils = torch.empty(len(rows), dtype=torch.long)
    spike_counts = torch.empty(len(rows), dtype=torch.float32)
    opportunities = torch.empty(len(rows), dtype=torch.float32)
    capture_rows = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            mark_progress("capture_example_start", index=index,
                          split=row.get("split"), branch=row.get("branch"), pair=row.get("pair"))
            target = int(core.encode_text(row["answer"])[0])
            foil = int(core.encode_text(row["foil"])[0])
            mark_progress("capture_example_tokens_ready", index=index,
                          target_id=target, foil_id=foil)
            trace = _role_trace_for(core, row["prompt"], row["branch"])
            mark_progress("capture_example_role_trace_ready", index=index,
                          trace_shape=list(trace.shape) if trace is not None else None,
                          trace_nnz=int(torch.count_nonzero(trace)) if trace is not None else 0)
            with core.evaluation_context():
                mark_progress("capture_example_evaluation_entered", index=index)
                core.moe_cortex.release_fast_spike_adaptation()
                mark_progress("capture_example_fast_adaptation_released", index=index)
                q = _prepare_live_query(core, row["prompt"])
                mark_progress("capture_example_query_ready", index=index)
                previous_trace = getattr(loop, "_active_role_aligned_trace", None)
                loop._active_role_aligned_trace = trace
                try:
                    ids, scores, out, _ = core._language_token_distribution(q, [], 0, use_tdr=True)
                    mark_progress("capture_example_forward_ready", index=index,
                                  candidate_count=len(ids) if ids is not None else 0)
                    if not ids or not isinstance(scores, torch.Tensor) or not bool(torch.isfinite(scores).all()):
                        raise ContractError(f"live capture produced no finite decoder scores at row {index}")
                    # Keep one tiny owned row while the transactional context
                    # restores loop.last_features in-place to the baseline.
                    feature = loop.last_features.detach().float().cpu().clone()
                    spike_count = int(loop.last_zonal_spike_count)
                    tick_count = max(1, len(tuple(getattr(out, "zone_event_frames", ()))))
                    raw_winner_id = int(ids[int(scores.argmax().item())])
                finally:
                    loop._active_role_aligned_trace = previous_trace
            if tuple(feature.shape) != (FEATURE_DIM,) or not bool(torch.isfinite(feature).all()):
                raise ContractError(f"live SLL feature at row {index} is not finite 516-D")
            feature_rows[index, :] = feature.numpy()
            feature_rows.flush()
            opportunities_count = tick_count * int(core.moe_cortex.n_columns) * int(core.moe_cortex.neurons_per_column)
            targets[index] = target
            foils[index] = foil
            spike_counts[index] = spike_count
            opportunities[index] = opportunities_count
            capture_rows.append({**row, "target_id": target, "foil_id": foil,
                                 "role_trace_sha256": tensor_sha256(trace) if trace is not None else None,
                                 "role_trace_nnz": int(torch.count_nonzero(trace)) if trace is not None else 0,
                                 "raw_decoder_winner_id": raw_winner_id,
                                 "raw_decoder_winner_text": core.decode_tokens([raw_winner_id]),
                                 "feature_sha256": tensor_sha256(feature),
                                 "feature_norm": float(feature.norm()),
                                 "zonal_spike_count": spike_count,
                                 "zonal_spike_opportunities": opportunities_count,
                                 "capture_status": "live_forward_read_only",
                                 "temporal_reset": "evaluation_context rollback + release_fast_spike_adaptation + reset_for_new_stimulus"})
            del ids, scores, out, q, feature, trace
            if index == 0 or (index + 1) % 8 == 0 or index + 1 == len(rows):
                mark_progress("capture_rows", completed=index + 1, total=len(rows))
    feature_rows.flush()
    # Persist each expensive forward immediately; only the tiny final [N,516]
    # cache is copied back into RAM for the train command's compact .pt format.
    feature_tensor = torch.from_numpy(np.asarray(feature_rows).copy()).unsqueeze(0)
    del feature_rows
    gc.collect()
    if tensor_sha256(loop.w_projector) != before_w or freeze_fingerprint(core) != before_frozen:
        raise ContractError("capture changed SLL or long-term cortical/Mesh weights")
    if int(loop.w_projector.shape[0]) != FEATURE_DIM or configured != 48:
        raise ContractError("capture lost its 516-D/48-synapse contract")
    data = {
        "format": FEATURE_FORMAT, "topology": TOPOLOGY, "d_vsa": VSA_DIM,
        "d_features": FEATURE_DIM, "feature_layout": FEATURE_LAYOUT,
        "sll_architecture_id": loop.architecture_id,
        "role_operator_sha256": role_sha, "role_operator_manifest": operator_manifest(),
        "role_vsa_source_sha256": sha256_file(root / "ziwago" / "cognition" / "language" / "role_vsa.py"),
        "base_checkpoint_sha256": base_sha,
        "base_checkpoint_path": str(base_path),
        "use_ngrams": False, "use_manual_domain_bias": False,
        "router_credit_enabled": False, "ca3_write_during_capture": False,
        "capture_learning": False, "capture_sleep": False,
        "capture_synapse_policy": {"scope": "per_instance_only", "instances": configured,
                                    "eligibility_threshold": 0.15,
                                    "hetero_ltd_suppress_inactive_pre": True,
                                    "global_USSynapseCfg_default_changed": False},
        "role_trace_route": "SLL binding block gated by post-Mesh support; no feature/logit bypass",
        "capture_load_telemetry": checkpoint_load,
        "features": feature_tensor,
        "target_ids": targets.unsqueeze(0),
        "foil_ids": foils.unsqueeze(0),
        "examples": capture_rows,
        "zonal_spike_counts": spike_counts.unsqueeze(0),
        "zonal_spike_opportunities": opportunities.unsqueeze(0),
        "capture_weight_sha256_before": before_w,
        "capture_weight_sha256_after": tensor_sha256(loop.w_projector),
        "frozen_weight_sha256_before": before_frozen,
        "frozen_weight_sha256_after": freeze_fingerprint(core),
    }
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, feature_path)
    report = {"status": "CAPTURE_COMPLETE", "feature_cache": str(feature_path),
              "feature_cache_sha256": sha256_file(feature_path),
              "base_checkpoint": str(base_path), "base_checkpoint_sha256": base_sha,
              "role_operator_sha256": role_sha,
              "role_vsa_source_sha256": data["role_vsa_source_sha256"],
              "streamed_feature_rows": str(row_path),
              "streamed_feature_rows_sha256": sha256_file(row_path),
              "progress_log": str(progress_path),
              "checkpoint_load": checkpoint_load,
              "captured_positions": len(capture_rows),
              "split_counts": {key: sum(row["split"] == key for row in capture_rows)
                               for key in ("gate1", "train16", "heldout8", "new16", "extra_fact")},
              "branch_counts": {key: sum(row.get("branch") == key for row in capture_rows)
                                for key in ("shift_on", "shift_off", "role_reversed")},
              "read_only_weight_checks": {"sll_projector_unchanged": before_w == tensor_sha256(loop.w_projector),
                                          "cortical_mesh_unchanged": before_frozen == freeze_fingerprint(core)},
              "role_trace_route": data["role_trace_route"],
              "resource": {"rss_bytes": process_rss_bytes(),
                           "process_peak_working_set_bytes": process_peak_working_set_bytes()}}
    report_path = Path(args.report).resolve() if args.report else feature_path.with_suffix(".capture.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return report


def configure_instance_synapses(core) -> int:
    count = 0
    for column in core.moe_cortex.columns:
        for synapse in (column.w_ff, column.w_fb, column.w_rec):
            synapse.eligibility_threshold = 0.15
            synapse.hetero_ltd_suppress_inactive_pre = True
            count += 1
    if count != 48:
        raise ContractError(f"expected 48 cortical synapse instances, configured {count}")
    return count


def _train(args) -> dict[str, Any]:
    root = Path(args.root).resolve()
    checkpoint = Path(args.base_checkpoint).resolve()
    feature_path = Path(args.feature_data).resolve()
    output = Path(args.out).resolve()
    if not checkpoint.is_file() or not feature_path.is_file():
        raise ContractError("base checkpoint and feature-data files must exist")
    if output.exists():
        raise ContractError(f"refusing to overwrite existing output: {output}")
    from ziwago.cognition.language.role_vsa import operator_manifest, operator_sha256
    base_sha = sha256_file(checkpoint)
    role_sha = operator_sha256()
    data = load_feature_data(feature_path, base_sha, role_sha)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ContractError("CUDA requested but unavailable")
    device = torch.device(args.device)
    if device.type == "cuda" and torch.cuda.device_count() < 1:
        raise ContractError("CUDA device is not initialized")

    started = time.perf_counter()
    core = build_core(root, args.seed)
    load_receipt = core.load_self_contained_checkpoint(
        checkpoint, mmap=(os.name != "nt"), transactional=False,
        adopt_checkpoint_tensors=True)
    gc.collect()
    # These are runtime ablations, not checkpoint-global learning defaults.
    core.use_ngrams = False
    core.moe_cortex.use_manual_domain_bias = False
    loop = core.spiking_language_loop
    loop.router_credit_enabled = False
    if loop.architecture_id != data["sll_architecture_id"] or int(loop.d_features) != FEATURE_DIM:
        raise ContractError("base checkpoint Coincidence SLL does not match feature data")
    synapses_configured = configure_instance_synapses(core)
    baseline_frozen_sha = freeze_fingerprint(core)

    examples = data["examples"]
    flat_target = data["target_ids"].reshape(-1)
    flat_foil = data["foil_ids"].reshape(-1)
    flat_features = data["features"].reshape(-1, FEATURE_DIM)
    train_indices = [i for i, row in enumerate(examples)
                     if row.get("split") == "train16" and row.get("branch") == "shift_on"]
    pre_indices = [i for i, row in enumerate(examples)
                   if row.get("split") in {"gate1", "train16", "heldout8"}]
    if len(train_indices) != 16:
        raise ContractError(f"Gate 2 requires 16 shift_on train positions, got {len(train_indices)}")
    pre_ids = sorted({int(flat_target[i]) for i in pre_indices}
                     | {int(flat_foil[i]) for i in pre_indices})
    late_indices = [i for i, row in enumerate(examples) if row.get("split") == "new16"]
    late_ids = sorted({int(flat_target[i]) for i in late_indices}
                      | {int(flat_foil[i]) for i in late_indices})
    already_present = sorted(set(late_ids).intersection(set(loop.token_ids)))
    if already_present:
        raise ContractError(
            "new16 names are not new to the base SLL vocabulary; refusing to call them post-load new names")
    loop.ensure_tokens(pre_ids)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        loop.w_projector = loop.w_projector.to(device)
        loop.last_features = loop.last_features.to(device)
        if getattr(loop, "decoder_axis", None) is not None:
            loop.decoder_axis = loop.decoder_axis.to(device)
    batch_x = flat_features[train_indices].unsqueeze(0).to(device)
    batch_y = flat_target[train_indices].unsqueeze(0).to(device)
    fit_started = time.perf_counter()
    receipts = []
    for _epoch in range(int(args.epochs)):
        receipts.append(loop.learn_batch(batch_x, batch_y, token_ids=loop.token_ids,
                                         task_modulation=1.0,
                                         modulators={"ach": 0.5, "da": 0.5}))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    fit_seconds = max(1e-9, time.perf_counter() - fit_started)
    fit_positions = len(train_indices) * int(args.epochs)
    positions_per_second = fit_positions / fit_seconds
    projector_stats = normalize_projector(loop)
    gate2 = evaluate_rows(loop, data, "train16", "shift_on")
    gate2["target_16_of_16"] = gate2["correct"] == 16

    gate1_rows = [i for i, row in enumerate(examples) if row.get("split") == "gate1"]
    gate1 = {"status": "NOT_CAPTURED"}
    if len(gate1_rows) == 2:
        a = flat_features[gate1_rows[0]].float()
        b = flat_features[gate1_rows[1]].float()
        cosine = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
        gate1 = {"cosine": cosine, "target_lt_0_5": cosine < 0.5,
                 "feature_sha256": [tensor_sha256(a), tensor_sha256(b)]}

    after_frozen_sha = freeze_fingerprint(core)
    if after_frozen_sha != baseline_frozen_sha:
        raise ContractError("external SLL readout training changed frozen cortical/Mesh weights")
    if device.type == "cuda":
        loop.w_projector = loop.w_projector.cpu()
        loop.last_features = loop.last_features.cpu()
        if getattr(loop, "decoder_axis", None) is not None:
            loop.decoder_axis = loop.decoder_axis.cpu()
        if isinstance(getattr(loop, "_projector_rms_state", None), torch.Tensor):
            loop._projector_rms_state = loop._projector_rms_state.cpu()
        gpu_peak_allocated = int(torch.cuda.max_memory_allocated(device))
        gpu_peak_reserved = int(torch.cuda.max_memory_reserved(device))
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_peak_allocated = 0
        gpu_peak_reserved = 0
        gpu_name = None

    rates = data["zonal_spike_counts"].sum() / data["zonal_spike_opportunities"].sum()
    feature_norms = feature_norm_corridors(data["features"])
    manifest = operator_manifest()
    contract = {
        "format": PACK_FORMAT,
        "version": 1,
        "topology": TOPOLOGY,
        "d_vsa": VSA_DIM,
        "d_features": FEATURE_DIM,
        "feature_layout": FEATURE_LAYOUT,
        "sll_architecture_id": loop.architecture_id,
        "role_operator_sha256": role_sha,
        "role_vsa_source_sha256": sha256_file(root / "ziwago" / "cognition" / "language" / "role_vsa.py"),
        "role_operator_manifest": manifest,
        "firing_rate_corridor": {
            "min": float((data["zonal_spike_counts"] / data["zonal_spike_opportunities"]).min()),
            "median": float((data["zonal_spike_counts"] / data["zonal_spike_opportunities"]).median()),
            "max": float((data["zonal_spike_counts"] / data["zonal_spike_opportunities"]).max()),
            "aggregate": float(rates), "source": "measured_feature_capture"},
        "feature_norm_corridors": feature_norms,
        "projector_norm_corridor": {"min": projector_stats["norm_min"],
                                    "max": projector_stats["norm_max"],
                                    "target": 1.0},
        "eligibility_policy": {"scope": "per_instance_only", "threshold": 0.15,
                               "hetero_ltd_suppress_inactive_pre": True,
                               "global_USSynapseCfg_default_changed": False,
                               "instances": synapses_configured},
        "runtime_constraints": {"use_ngrams": False,
                                "use_manual_domain_bias": False,
                                "router_credit_enabled": False,
                                "ca3_write_during_training": False},
        "base_checkpoint_sha256": base_sha,
        "feature_data_sha256": sha256_file(feature_path),
        "ca3_bootstrap": {"status": "omitted", "source_tag_if_supplied": "bootstrap_pack"},
        "training_scope": "SLL.learn_batch readout only; columns and Mesh copied unchanged from base checkpoint",
    }
    training = {
        "device": str(device), "gpu_name": gpu_name, "epochs": int(args.epochs),
        "train_positions": fit_positions, "elapsed_fit_s": fit_seconds,
        "positions_per_second": positions_per_second,
        "live_reference_ms_per_position": (LIVE_CUDA_REFERENCE_MS_PER_POSITION
                                            if device.type == "cuda"
                                            else LIVE_CPU_REFERENCE_MS_PER_POSITION),
        "live_reference_positions_per_second": 1000.0 / (
            LIVE_CUDA_REFERENCE_MS_PER_POSITION if device.type == "cuda"
            else LIVE_CPU_REFERENCE_MS_PER_POSITION),
        "speedup_vs_user_reference": positions_per_second / (
            1000.0 / (LIVE_CUDA_REFERENCE_MS_PER_POSITION if device.type == "cuda"
                      else LIVE_CPU_REFERENCE_MS_PER_POSITION)),
        "peak_rss_bytes": process_rss_bytes(),
        "checkpoint_mmap_used": bool(load_receipt.get("checkpoint_mmap_used")),
        "peak_vram_allocated_bytes": gpu_peak_allocated,
        "peak_vram_reserved_bytes": gpu_peak_reserved,
        "frozen_weights_sha256_before": baseline_frozen_sha,
        "frozen_weights_sha256_after": after_frozen_sha,
        "projector": projector_stats,
        "gate1_feature_probe": gate1, "sll_readout_train_probe": gate2,
        "full_generation_gates": "evaluated only after fresh package load; results in report",
        "batch_receipts": receipts,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    core.save_self_contained_checkpoint(
        output,
        extra_metadata={"knowledge_pack_contract": contract,
                        "knowledge_pack_training": training},
        use_fp16=False, reuse_tensors=True)
    saved_w_sha = tensor_sha256(loop.w_projector)
    fresh_roundtrip = {"status": "DEFERRED_TO_VERIFY_LOAD",
                       "projector_sha256_before_save": saved_w_sha,
                       "acceptance_scope": "verify-load performs fresh 16x1024 live forward and generation gates"}
    # ``loop`` owns the large SLL and can otherwise keep the organism's banks
    # alive after deleting ``core`` while the report and CUDA cleanup run.
    del loop
    del core
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed_all = time.perf_counter() - started
    report = {"status": "PACK_COMPILED", "pack": str(output),
              "pack_sha256": sha256_file(output),
              "saved_projector_sha256": saved_w_sha,
              "training": training, "fresh_load_rescore": fresh_roundtrip,
              "elapsed_total_s": elapsed_all}

    # Save the report before releasing the full organism. A separate verify
    # command can load the package into a fresh instance under the same limiter.
    report_path = Path(args.report).resolve() if args.report else output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                      allow_nan=False), encoding="utf-8")
    return report


def _live_forward(core, row: dict[str, Any], branch: str, *, transactional: bool = True):
    loop = core.spiking_language_loop
    trace = _role_trace_for(core, str(row["prompt"]), branch)

    def run():
        core.moe_cortex.release_fast_spike_adaptation()
        q = _prepare_live_query(core, str(row["prompt"]))
        previous_trace = getattr(loop, "_active_role_aligned_trace", None)
        loop._active_role_aligned_trace = trace
        try:
            with torch.no_grad():
                ids, logits, out, _ = core._language_token_distribution(q, [], 0, use_tdr=True)
            if not ids or not isinstance(logits, torch.Tensor) or not bool(torch.isfinite(logits).all()):
                raise ContractError(f"live decoder produced no finite logits for {row['pair']}")
            eligible = torch.ones(len(ids), dtype=torch.bool, device=logits.device)
            eos_id = int(getattr(core, "eos_token_id", 50256))
            for index, token_id in enumerate(ids):
                if int(token_id) == eos_id:
                    eligible[index] = False  # min_new_tokens=1 at position zero
            if not bool(eligible.any()):
                raise ContractError("no output token remains after the position-zero EOS rule")
            selected = int(logits.masked_fill(~eligible, -torch.inf).argmax().item())
            feature = loop.last_features.detach().float().cpu().clone()
            return {
                "predicted_id": int(ids[selected]),
                "predicted_text": core.decode_tokens([int(ids[selected])]),
                "feature": feature,
                "feature_sha256": tensor_sha256(feature),
                "feature_norm": float(feature.norm()),
                "zonal_spikes": int(loop.last_zonal_spike_count),
                "mesh_winners": int(loop.last_mesh_winner_count),
                "physical_ticks": int(len(tuple(getattr(out, "zone_event_frames", ())))),
                "role_trace_sha256": tensor_sha256(trace) if trace is not None else None,
                "role_trace_nnz": int(torch.count_nonzero(trace)) if trace is not None else 0,
                "target_score": (float(logits[loop.token_to_col[int(row["target_id"])]])
                                 if int(row["target_id"]) in loop.token_to_col else None),
                "foil_score": (float(logits[loop.token_to_col[int(row["foil_id"])]])
                               if int(row["foil_id"]) in loop.token_to_col else None),
                "out": out,
            }
        finally:
            loop._active_role_aligned_trace = previous_trace

    if transactional:
        with core.evaluation_context():
            result = run()
    else:
        result = run()
    return result


def _live_score_rows(core, data: dict[str, Any], split: str,
                     branch: str = "shift_on") -> dict[str, Any]:
    rows = [row for row in data["examples"]
            if row.get("split") == split and row.get("branch") == branch]
    predictions = []
    for row in rows:
        result = _live_forward(core, row, branch, transactional=True)
        result.update({"pair": row["pair"], "prompt": row["prompt"],
                       "answer": row["answer"], "foil": row["foil"],
                       "target_correct": result["predicted_id"] == int(row["target_id"]),
                       "partner_selected": result["predicted_id"] == int(row["foil_id"])})
        result.pop("feature", None)
        result.pop("out", None)
        predictions.append(result)
    return {"correct": sum(bool(row["target_correct"]) for row in predictions),
            "partner_selected": sum(bool(row["partner_selected"]) for row in predictions),
            "total": len(predictions), "per_pair": predictions}


def _verify(args) -> dict[str, Any]:
    root = Path(args.root).resolve()
    pack_path = Path(args.pack).resolve()
    feature_path = Path(args.feature_data).resolve()
    if not pack_path.is_file() or not feature_path.is_file():
        raise ContractError("verify-load requires existing pack and feature-data files")
    from ziwago.cognition.language.role_vsa import operator_sha256
    # The cache is independently checked before constructing the fresh organism.
    # The loader then verifies the same base SHA embedded in the compiled pack.
    feature_payload = torch.load(str(feature_path), map_location="cpu", weights_only=True)
    if not isinstance(feature_payload, dict) or not isinstance(feature_payload.get("base_checkpoint_sha256"), str):
        raise ContractError("feature cache has no source checkpoint SHA-256")
    data = load_feature_data(feature_path, feature_payload["base_checkpoint_sha256"], operator_sha256())
    del feature_payload
    core = build_core(root, args.seed)
    receipt = core.load_knowledge_pack(
        pack_path, transactional=False, mmap=(os.name != "nt"),
        adopt_checkpoint_tensors=False)
    if receipt.get("base_checkpoint_sha256") != data["base_checkpoint_sha256"]:
        raise ContractError("compiled pack and capture cache use different base checkpoint SHA-256 values")
    if sha256_file(feature_path) != receipt.get("feature_data_sha256"):
        raise ContractError("compiled pack feature-data SHA-256 does not match the supplied cache")
    loop = core.spiking_language_loop
    base_w_sha = tensor_sha256(loop.w_projector)
    if loop.router_credit_enabled or core.use_ngrams or core.moe_cortex.use_manual_domain_bias:
        raise ContractError("runtime ablations did not remain OFF after package load")

    gate2_before_warmup = _live_score_rows(core, data, "train16", "shift_on")
    heldout8_before_warmup = {
        branch: _live_score_rows(core, data, "heldout8", branch)
        for branch in ("shift_on", "shift_off", "role_reversed")}

    warmup_row = next(row for row in data["examples"]
                      if row.get("split") == "train16" and row.get("branch") == "shift_on")
    warmup_frozen_before = warmup_frozen_fingerprint(core)
    with core.freeze_internal_warmup() as warmup_receipt:
        warmup_forward = _live_forward(core, warmup_row, "shift_on", transactional=False)
        warmup_learn = loop.learn(
            warmup_forward["out"], int(warmup_row["target_id"]), token_ids=loop.token_ids,
            task_modulation=1.0, modulators=core.modulator_bundle())
        warmup_receipt["learn_result"] = dict(warmup_learn)
        warmup_receipt["fresh_zonal_spikes"] = warmup_forward["zonal_spikes"]
        warmup_receipt["fresh_mesh_winners"] = warmup_forward["mesh_winners"]
    warmup_frozen_after = warmup_frozen_fingerprint(core)
    if warmup_frozen_before != warmup_frozen_after:
        raise ContractError("freeze_internal_warmup changed a receiver declared frozen")

    gate2_after_warmup = _live_score_rows(core, data, "train16", "shift_on")
    heldout8_after_warmup = {
        branch: _live_score_rows(core, data, "heldout8", branch)
        for branch in ("shift_on", "shift_off", "role_reversed")}
    new_rows = [row for row in data["examples"] if row.get("split") == "new16"]
    new_ids = sorted({int(row[key]) for row in new_rows for key in ("target_id", "foil_id")})
    existing = set(loop.token_ids)
    if existing.intersection(new_ids):
        raise ContractError("new16 tokens were not actually absent before post-load registration")
    loop.ensure_tokens(new_ids)
    new_added = sorted(set(loop.token_ids) - existing)
    if set(new_ids) != set(new_added):
        raise ContractError("ensure_tokens did not register exactly the expected new16 token IDs")
    new16_after_warmup = {
        branch: _live_score_rows(core, data, "new16", branch)
        for branch in ("shift_on", "shift_off", "role_reversed")}

    extra = next(row for row in data["examples"] if row.get("split") == "extra_fact")
    extra_ids = sorted({int(extra["target_id"]), int(extra["foil_id"])})
    loop.ensure_tokens(extra_ids)
    projector_before_extra = tensor_sha256(loop.w_projector)
    mesh_before_extra = freeze_fingerprint(core)
    extra_forward = _live_forward(core, extra, "shift_on", transactional=False)
    extra_update = loop.learn(
        extra_forward["out"], int(extra["target_id"]), token_ids=loop.token_ids,
        task_modulation=1.0, modulators=core.modulator_bundle())
    extra_after_forward = _live_forward(core, extra, "shift_on", transactional=True)
    projector_after_extra = tensor_sha256(loop.w_projector)
    mesh_after_extra = freeze_fingerprint(core)
    retention = {
        "train16_shift_on": _live_score_rows(core, data, "train16", "shift_on"),
        "heldout8_shift_on": _live_score_rows(core, data, "heldout8", "shift_on"),
        "new16_shift_on": _live_score_rows(core, data, "new16", "shift_on"),
    }
    result = {
        "status": "LIVE_VERIFY_COMPLETE",
        "pack": str(pack_path), "feature_data": str(feature_path),
        "load_receipt": receipt,
        "projector_sha256_after_load": base_w_sha,
        "gate2_train16_before_warmup": gate2_before_warmup,
        "gate3_heldout8_before_warmup": heldout8_before_warmup,
        "warmup": warmup_receipt,
        "warmup_frozen_state_sha256": {"before": warmup_frozen_before,
                                       "after": warmup_frozen_after,
                                       "unchanged": warmup_frozen_before == warmup_frozen_after},
        "gate2_train16_after_warmup": gate2_after_warmup,
        "gate3_heldout8_after_warmup": heldout8_after_warmup,
        "gate3_new16_after_warmup": new16_after_warmup,
        "new16_token_ids_registered_after_gate2": new_added,
        "extra_fact_online_learning": {
            "pair": extra["pair"], "prompt": extra["prompt"],
            "answer": extra["answer"], "foil": extra["foil"],
            "prediction_before_learning": extra_forward["predicted_text"],
            "prediction_after_learning": extra_after_forward["predicted_text"],
            "target_correct_after_learning": extra_after_forward["predicted_id"] == int(extra["target_id"]),
            "target_correct_before_learning": extra_forward["predicted_id"] == int(extra["target_id"]),
            "update": extra_update,
            "projector_sha256_before": projector_before_extra,
            "projector_sha256_after": projector_after_extra,
            "projector_changed": projector_before_extra != projector_after_extra,
            "cortical_mesh_sha256_before": mesh_before_extra,
            "cortical_mesh_sha256_after": mesh_after_extra,
            "cortical_mesh_changed": mesh_before_extra != mesh_after_extra,
        },
        "retention_after_extra_fact": retention,
        "retention_gate": {
            "train16_preserved": retention["train16_shift_on"]["correct"] == 16,
            "heldout8_shift_on_preserved": retention["heldout8_shift_on"]["correct"] >= 7,
            "new16_shift_on_preserved": retention["new16_shift_on"]["correct"] >= 15,
        },
        "acceptance_scope": "real 16x1024 live forward and SLL learning; not just cache rescoring",
    }
    report_path = Path(args.report).resolve() if args.report else pack_path.with_suffix(".verify.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return result


def _schema() -> dict[str, Any]:
    return {
        "format": FEATURE_FORMAT,
        "topology": TOPOLOGY,
        "d_vsa": VSA_DIM,
        "d_features": FEATURE_DIM,
        "feature_layout": FEATURE_LAYOUT,
        "sll_architecture_id": "mesh-coincidence-v1-64x2-history",
        "required_fields": [
            "base_checkpoint_sha256", "role_operator_sha256", "features[B,L,516]",
            "role_vsa_source_sha256",
            "target_ids[B,L]", "foil_ids[B,L]", "examples[B*L]",
            "zonal_spike_counts[B,L]", "zonal_spike_opportunities[B,L]",
            "use_ngrams=false", "use_manual_domain_bias=false",
            "ca3_write_during_capture=false"],
        "example_splits": ["gate1", "train16", "heldout8", "new16", "extra_fact"],
        "heldout_branches": ["shift_on", "shift_off", "role_reversed"],
        "notes": [
            "Features must come from the authentic 16x1024 live forward path.",
            "new16 names must be absent from the base SLL vocabulary and are registered after Gate 2.",
            "Only train16/shift_on rows are passed to learn_batch.",
            "extra_fact is reserved for an in-organism online lesson after warmup.",
            "No captured feature is synthesized from role labels or answer IDs."],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    schema_parser = sub.add_parser("schema", help="print the strict feature-cache schema")
    schema_parser.add_argument("--out", type=Path)
    train = sub.add_parser("train", help="fit SLL W and compile a full compatible checkpoint")
    train.add_argument("--root", type=Path, default=ROOT)
    train.add_argument("--base-checkpoint", type=Path, required=True)
    train.add_argument("--feature-data", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--report", type=Path)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--seed", type=int, default=20261224)
    train.add_argument("--epochs", type=int, default=1)
    capture = sub.add_parser("capture", help="capture real 16x1024 live SLL features without learning")
    capture.add_argument("--root", type=Path, default=ROOT)
    base_group = capture.add_mutually_exclusive_group(required=True)
    base_group.add_argument("--base-checkpoint", type=Path,
                            help="existing read-only self-contained source checkpoint")
    base_group.add_argument("--create-base-checkpoint", type=Path,
                            help="save a fresh 16x1024 source checkpoint before capture")
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--report", type=Path)
    capture.add_argument("--seed", type=int, default=20261224)
    verify = sub.add_parser("verify-load", help="warm and evaluate a pack in a fresh 16x1024 live organism")
    verify.add_argument("--root", type=Path, default=ROOT)
    verify.add_argument("--pack", type=Path, required=True)
    verify.add_argument("--feature-data", type=Path, required=True)
    verify.add_argument("--report", type=Path)
    verify.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)
    try:
        if args.command == "schema":
            encoded = json.dumps(_schema(), indent=2, ensure_ascii=False)
            if args.out:
                args.out.write_text(encoded, encoding="utf-8")
            else:
                print(encoded)
        elif args.command == "capture":
            print(json.dumps(_capture(args), indent=2, ensure_ascii=False, allow_nan=False))
        elif args.command == "train":
            print(json.dumps(_train(args), indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(json.dumps(_verify(args), indent=2, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"status": "BLOCKED", "error_type": type(exc).__name__,
                          "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
