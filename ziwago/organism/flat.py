"""Плоский организм v14/v19 — слой ziwago/organism (B.2, устранение инверсии слоёв).

ZiwagoPureSynapticDialogueOrganismV14 + SixDialogCorporaStreamer +
_bpe_tokenize_raw_pairs_worker перенесены verbatim из
train_ziwago_v14_pure_synaptic_dialogue.py (этап B.2). Тренер v14 ре-экспортирует
их для обратной совместимости; ziwago/ больше не импортирует train_*.
"""
from __future__ import annotations

import copy
from collections import deque
from contextlib import contextmanager, nullcontext
import datetime
import hashlib
import inspect
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
import threading
import zipfile
import weakref
from functools import wraps
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ziwago.organism.physiology import OrganismPhysiology
from ziwago.chemistry.modulators import _finite_real
from ziwago.config import ChemistryCfg, HomeostasisCfg, USNeuronCfg, USSynapseCfg
from ziwago.core.sdr import CompositionalVSABPEEncoder, _exact_nonnegative_id
from ziwago.cortex.moe_cortex import (
    SparselyGatedCorticalMoE, export_runtime_paths, export_runtime_tree,
    load_runtime_paths, load_runtime_tree, _prepare_overlap_safe_sources,
    validate_runtime_tree_data, compact_generation_snapshots, _runtime_tensor_bytes_equal,
    _RUNTIME_GENERATOR_MEMO,
)
from ziwago.cortex.spiking_language import (
    SpikingLanguageLoop, _PREDICTIONS, require_quiescent_prediction_credit,
    without_prediction_credit,
)
from ziwago.cortex.afferent_delivery import recovery_window
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.evaluation.gates import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointCompatibilityError,
    copy_checkpoint_tensor,
    compute_tokenizer_sha256,
    evaluate_grammar_and_artifacts,
    validate_self_contained_checkpoint,
)
from ziwago.app.tokenizer import (
    _GPT2_PAT, _bpe_encode_piece, _init_bpe_worker, _worker_bpe_state,
)
import ziwago.app.tokenizer as _gpt2_mod
from ziwago.cognition.language.predictive_readout import PredictiveCodingCorticalReadout
from ziwago.cognition.language.source_reliability import (
    mix_weighted_source_cues, validate_source_gains,
)
from ziwago.cognition.memory.role_filler import ThetaGammaRoleFillerBinder
from ziwago.cognition.dialogue import ConversationalDialogueState


# A serialized historical apical-cache receipt is not itself proof that it
# was produced by the current readout, threshold or process. Keep that live
# proof local, while retaining the existing hash-covered receipt schema.
_APICAL_CACHE_DEPENDENCIES = (
    "w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience",
    "w_episode_trace", "w_episode_trace_len", "sdr_column_usage",
)
_APICAL_CACHE_ADMISSIONS = weakref.WeakKeyDictionary()


def _apical_receipt_signature(receipt):
    """Independent immutable value witness for the current cache receipt."""
    trace = receipt.get("trace")
    if not isinstance(trace, list) or any(type(token) is not int for token in trace):
        return None
    return (receipt.get("key"), receipt.get("memory_stamp"), receipt.get("pole_idx"),
            receipt.get("resonance"), tuple(trace), receipt.get("trace_status"))


def _copy_apical_receipt(receipt):
    # The query/stamp nested tuples and other receipt values are immutable;
    # the ordered episode IDs are a list, never return the owner's list.
    return dict(receipt, trace=list(receipt["trace"]))


# Frozen reference values must be realizable outputs of the existing raw
# neuromodulator equations. Additive channels allow zero; scale channels do
# not. This is a read-only schema check, not a recalibration policy.
_NEUROMOD_REFERENCE_BOUNDS = (
    ("cortical_gain", 0.5, 2.0),
    ("readout_gain", 0.5, 2.0),
    ("threshold_shift", -0.02, 0.02),
    ("pc_gain", 0.5, 1.5),
    ("retrieval_budget_gain", 0.75, 1.5),
    ("eos_bias", -0.3, 0.3),
)
_NEUROMOD_ADDITIVE_CHANNELS = frozenset(("threshold_shift", "eos_bias"))


def _validated_neuromod_reference(reference, *, allow_missing: bool = False) -> dict:
    """Admit existing channels without changing the frozen operating point.

    Only the explicit legacy migration can admit absent channels for a
    documented backfill. Never normalize a corrupt persisted baseline into an
    apparently valid one or replace a stored zero denominator with 1.
    """
    if reference is None and allow_missing:
        return {}
    if reference is not None and not isinstance(reference, dict):
        raise ValueError("Neuromodulatory reference must be a channel dictionary")
    if reference is None or (not reference and not allow_missing):
        raise RuntimeError(
            "Neuromodulatory reference is missing; initialize the organism "
            "or run the explicit legacy checkpoint migration before use.")
    missing = [key for key, _, _ in _NEUROMOD_REFERENCE_BOUNDS if key not in reference]
    if missing and not allow_missing:
        raise RuntimeError(
            "Neuromodulatory reference channels are missing: " + ", ".join(missing)
            + "; run the explicit legacy checkpoint migration before use.")
    values = {}
    for key, low, high in _NEUROMOD_REFERENCE_BOUNDS:
        if key in reference:
            value = _finite_real("neuromodulatory reference " + key, reference[key])
            if not low <= value <= high:
                raise ValueError(
                    f"neuromodulatory reference {key} must be in [{low}, {high}]")
            values[key] = value
    return values


_EVALUATION_MUTATORS = (
    "learn", "train_", "imprint_", "consolidate", "structural_plasticity",
    "promote_", "register_", "record_turn", "link_sequential", "protect_rows",
    "apply_sparse_update", "apply_metaplasticity", "inject_apical_error", "local_stdp",
    # These update persistent synaptic topology/scaffold or the epoch baseline,
    # but do not use the generic learn= API and were therefore missed by the
    # evaluation patch plan. Keep them explicitly read-only during evaluation.
    "pin_top_block_sparse_lanes", "capture_epoch0_snapshot", "trigger_chabc_event",
    "record_observed_turn",
)
_EVALUATION_PATCH_PLAN_CACHE: Dict[type, Tuple[Tuple[str, str, object], ...]] = {}


_EVALUATION_BACKUP_CHUNK_BYTES = 8 * 1024 * 1024
_ORGANISM_INIT_RNG_LOCK = threading.RLock()
_LANGUAGE_SON_VTE_RECEIPT_PATHS = (
    ("total_vte_simulations",), ("last_vte_best_idx",),
    ("last_vte_logs",), ("last_vte_d1_go_gate",),
)
_LANGUAGE_SON_DYNAMIC_PATHS_BASE = (
    ("current_stimulus_vec",), ("running_thought_vec",), ("v_son",),
    ("r_son",), ("epistemic_drive",), ("prev_free_energy",),
    ("total_son_steps",), ("total_motor_stops_triggered",),
    ("total_dissonance_interventions",),
    ("elig_son",),
    ("gw", "x"), ("gw", "gate"), ("gw", "ignition"),
    ("gw", "last_coherence"), ("gw", "energy_hist"), ("gw", "telemetry"),
    ("meta_head", "w_out"), ("meta_head", "b_out"),
    ("meta_head", "gw_centroid"), ("meta_head", "h_state"),
    ("meta_head", "trace_gw"), ("meta_head", "trace_pre"),
    ("meta_head", "err_hist"), ("meta_head", "conf_hist"),
    ("meta_head", "_noise_streams"),
) + _LANGUAGE_SON_VTE_RECEIPT_PATHS
_LANGUAGE_SON_DYNAMIC_PATHS_RESERVOIR = (
    ("meta_head", "w_in"), ("meta_head", "w_rec"),
)


def _native_ranked_indices(logits: torch.Tensor, k: int) -> List[int]:
    """Descending raw score, breaking exact ties by native vocabulary column.

    ``topk`` does not guarantee a consistent order of tied values. Preserve
    native argmax semantics without biasing scores or doing a full sort for
    greedy single-path generation.
    """
    if k <= 0:
        return []
    if k == 1:
        return [int(logits.argmax())]
    return torch.argsort(logits, descending=True, stable=True)[:k].tolist()


def _move_runtime_tree(value, device, memo=None, skip_ids=None):
    """Move tensor state in a project object graph, preserving exact aliases.

    Random generators are deliberately left on their construction device:
    the live stochastic call sites use CPU factories without a ``device``
    argument. Moving those generators would make the existing calls invalid
    and cross-device generator state is not a portable bit stream.
    """
    if memo is None:
        memo = {}
    if skip_ids is None:
        skip_ids = set()
    object_id = id(value)
    if object_id in skip_ids:
        memo[object_id] = value
        return value
    if object_id in memo:
        return memo[object_id]
    if isinstance(value, torch.Tensor):
        moved = value.to(device=device)
        memo[object_id] = moved
        return moved
    if isinstance(value, torch.Generator):
        memo[object_id] = value
        return value
    if value is None or isinstance(value, (bool, int, float, str, bytes, Path)):
        return value
    if isinstance(value, torch.nn.Module):
        moved = value.to(device=device)
        memo[object_id] = moved
        return moved
    if isinstance(value, dict):
        memo[object_id] = value
        for key, child in tuple(value.items()):
            value[key] = _move_runtime_tree(child, device, memo, skip_ids)
        return value
    if isinstance(value, list):
        memo[object_id] = value
        for index, child in enumerate(value):
            value[index] = _move_runtime_tree(child, device, memo, skip_ids)
        return value
    if isinstance(value, deque):
        moved = deque((_move_runtime_tree(child, device, memo, skip_ids) for child in value),
                      maxlen=value.maxlen)
        memo[object_id] = moved
        return moved
    if isinstance(value, tuple):
        moved_items = tuple(_move_runtime_tree(child, device, memo, skip_ids) for child in value)
        moved = type(value)(*moved_items) if hasattr(value, "_fields") else moved_items
        memo[object_id] = moved
        return moved
    if isinstance(value, set):
        moved = {_move_runtime_tree(child, device, memo, skip_ids) for child in value}
        memo[object_id] = moved
        return moved
    if hasattr(value, "__dict__") and type(value).__module__.startswith("ziwago."):
        memo[object_id] = value
        attributes = vars(value)
        for name, child in tuple(attributes.items()):
            moved = _move_runtime_tree(child, device, memo, skip_ids)
            if moved is not child:
                attributes[name] = moved
        return value
    return value


def _preserve_constructor_rng(initializer):
    """Keep seeded module construction from advancing process-global RNGs.

    The organism still seeds legacy constructors while it is being built, but
    restores the host process streams on exit.  The lock serializes organism
    construction so two constructors cannot interleave their temporary seeds.
    """
    @wraps(initializer)
    def wrapped(self, *args, **kwargs):
        import numpy as np

        with _ORGANISM_INIT_RNG_LOCK:
            py_state = random.getstate()
            torch_state = torch.get_rng_state()
            cuda_states = (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_initialized() else None)
            numpy_state = np.random.get_state()
            try:
                return initializer(self, *args, **kwargs)
            finally:
                random.setstate(py_state)
                torch.set_rng_state(torch_state)
                if cuda_states is not None:
                    torch.cuda.set_rng_state_all(cuda_states)
                np.random.set_state(numpy_state)
    return wrapped


def _clone_checkpoint_containers(value, memo=None):
    """Copy checkpoint containers while preserving tensor storage and aliases.

    Loader migrations replace dictionary entries and remove redundant fields;
    this lightweight graph copy keeps caller-owned preloaded payloads intact
    without making a second copy of multi-gigabyte tensor storage.
    """
    if memo is None:
        memo = {}
    if isinstance(value, torch.Tensor) or value is None or isinstance(
            value, (str, bytes, int, float, bool)):
        return value
    ident = id(value)
    if ident in memo:
        return memo[ident]
    if isinstance(value, dict):
        result = {}
        memo[ident] = result
        result.update((key, _clone_checkpoint_containers(child, memo))
                      for key, child in value.items())
        return result
    if isinstance(value, list):
        result = []
        memo[ident] = result
        result.extend(_clone_checkpoint_containers(child, memo) for child in value)
        return result
    if isinstance(value, tuple):
        result = tuple(_clone_checkpoint_containers(child, memo) for child in value)
        memo[ident] = result
        return result
    return value


def _release_matching_checkpoint_tensor_owners(current, state, *,
                                                min_bytes: int = 1 << 20,
                                                _seen: Optional[set] = None,
                                                _stats: Optional[Dict[str, int]] = None):
    """Free fresh constructor tensors that an explicit restore will replace.

    This is only used by disposable, non-transactional knowledge-pack loads.
    Leaving an empty placeholder prevents ``load_runtime_tree`` from comparing
    an old random bank with its mmap source (which faults both into RAM) and
    lets the checkpoint storage become the live owner directly.
    """
    if _seen is None:
        _seen = set()
    if _stats is None:
        _stats = {"tensors": 0, "bytes": 0}
    if isinstance(state, torch.Tensor):
        if (isinstance(current, torch.Tensor)
                and int(current.numel()) * int(current.element_size()) >= int(min_bytes)):
            empty = torch.empty((0,), dtype=current.dtype, device=current.device)
            _stats["tensors"] = _stats.get("tensors", 0) + 1
            _stats["bytes"] = _stats.get("bytes", 0) + int(current.numel()) * int(current.element_size())
            if isinstance(current, torch.nn.Parameter):
                empty = torch.nn.Parameter(empty, requires_grad=current.requires_grad)
            return empty
        return current
    if isinstance(state, dict):
        if "__object_ref__" in state:
            return current
        if "state" in state and "runtime_version" in state:
            return _release_matching_checkpoint_tensor_owners(
                current, state["state"], min_bytes=min_bytes, _seen=_seen,
                _stats=_stats)
        if state.get("__object__") and isinstance(state.get("attributes"), dict):
            object_id = state.get("__object_id__")
            if object_id is not None:
                if object_id in _seen:
                    return current
                _seen.add(object_id)
            if current is None:
                return current
            for name, child_state in state["attributes"].items():
                child_current = getattr(current, name, None)
                replacement = _release_matching_checkpoint_tensor_owners(
                    child_current, child_state, min_bytes=min_bytes, _seen=_seen,
                    _stats=_stats)
                if replacement is not child_current:
                    setattr(current, name, replacement)
            return current
        if isinstance(current, dict):
            for name, child_state in state.items():
                child_current = current.get(name)
                replacement = _release_matching_checkpoint_tensor_owners(
                    child_current, child_state, min_bytes=min_bytes, _seen=_seen,
                    _stats=_stats)
                if replacement is not child_current:
                    current[name] = replacement
        elif current is not None:
            for name, child_state in state.items():
                child_current = getattr(current, name, None)
                replacement = _release_matching_checkpoint_tensor_owners(
                    child_current, child_state, min_bytes=min_bytes, _seen=_seen)
                if replacement is not child_current:
                    setattr(current, name, replacement)
        return current
    if isinstance(state, list) and isinstance(current, list):
        for index, child_state in enumerate(state[:len(current)]):
            child_current = current[index]
            replacement = _release_matching_checkpoint_tensor_owners(
                child_current, child_state, min_bytes=min_bytes, _seen=_seen,
                _stats=_stats)
            if replacement is not child_current:
                current[index] = replacement
    return current


def _sha256_checkpoint_file(ckpt_path: Path) -> str:
    digest = hashlib.sha256()
    with Path(ckpt_path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_checkpoint_payload(ckpt_path: Path, *, mmap: bool = False):
    """Load a checkpoint, using read-only file-backed tensors when supported.

    The runtime restore path only mutates copied Python containers; tensors are
    read as sources and copied into live owners.  Keep ordinary loading as the
    default for legacy callers, and use mmap only for zip-format files when the
    installed Torch exposes that option.  Unsupported mmap formats fall back
    explicitly; allocation errors do not silently trigger a higher-memory retry.
    """
    ckpt_path = Path(ckpt_path)
    if mmap and zipfile.is_zipfile(ckpt_path):
        try:
            return torch.load(str(ckpt_path), map_location="cpu", weights_only=True, mmap=True), True
        except (TypeError, RuntimeError) as exc:
            message = str(exc).lower()
            if not any(marker in message for marker in ("mmap", "memory map", "zip")):
                raise
    return torch.load(str(ckpt_path), map_location="cpu", weights_only=True), False


def _merge_checkpoint_metadata(payload: Dict[str, object], extra_metadata) -> None:
    """Keep caller metadata from overwriting the checkpoint's schema fields."""
    if extra_metadata is None:
        return
    if not isinstance(extra_metadata, dict):
        raise TypeError("extra_metadata must be a mapping")
    collisions = set(payload).intersection(extra_metadata)
    if collisions:
        names = ", ".join(sorted(str(key) for key in collisions))
        raise ValueError(f"extra_metadata cannot replace checkpoint fields: {names}")
    payload.update(extra_metadata)


def _runtime_tensor_chunks(tensor: torch.Tensor):
    """Yield bounded logical chunks as ``(selector, view)`` for disk snapshots."""
    chunk_elements = max(1, _EVALUATION_BACKUP_CHUNK_BYTES // tensor.element_size())
    if tensor.ndim == 0:
        yield None, tensor.reshape(1)
    elif tensor.is_contiguous():
        flat = tensor.view(-1)
        for start in range(0, flat.numel(), chunk_elements):
            end = min(flat.numel(), start + chunk_elements)
            yield (start, end), flat[start:end]
    else:
        row_elements = math.prod(tensor.shape[1:]) if tensor.ndim > 1 else 1
        rows_per_chunk = max(1, chunk_elements // max(1, row_elements))
        for start in range(0, tensor.shape[0], rows_per_chunk):
            end = min(tensor.shape[0], start + rows_per_chunk)
            yield (start, end), tensor[start:end]


def _write_runtime_tensor_backups(
        versions: Dict[int, Tuple[torch.Tensor, int]], backup_path: Path
        ) -> Dict[int, Dict[str, object]]:
    """Stream version-tracked tensors to disk without cloning their full storage."""
    backups: Dict[int, Dict[str, object]] = {}
    with backup_path.open("wb") as stream:
        for tensor_id, (tensor, _version) in versions.items():
            offset = stream.tell()
            digests = []
            for _selector, chunk in _runtime_tensor_chunks(tensor.detach()):
                cpu_chunk = chunk.detach().to(device="cpu").contiguous()
                raw = cpu_chunk.view(torch.uint8).numpy().tobytes()
                digests.append(hashlib.sha256(raw).digest())
                stream.write(raw)
            backups[tensor_id] = {
                "offset": offset,
                "shape": tuple(tensor.shape),
                "dtype": tensor.dtype,
                # Trust the before-image at capture, not a possibly damaged
                # later read. Keep bounded per-chunk hashes in live metadata.
                "chunk_sha256": tuple(digests),
            }
        stream.flush()
        os.fsync(stream.fileno())
    return backups


def _runtime_tensor_matches_backup(tensor: torch.Tensor, backup: Dict[str, object]) -> bool:
    """Content admission against the authenticated logical chunks (no disk read).

    This is deliberately separate from the cheap native version guard. Raw
    storage/NumPy/.data writers may not bump Tensor._version; scanning every
    aliased tensor is expensive and is opt-in for strict forensic evaluation.
    No numeric comparison or dtype conversion is permitted.
    """
    if (not isinstance(backup, dict) or tuple(tensor.shape) != backup.get("shape")
            or tensor.dtype != backup.get("dtype")):
        return False
    digests = backup.get("chunk_sha256")
    if not isinstance(digests, tuple):
        return False
    count = 0
    for index, (_, chunk) in enumerate(_runtime_tensor_chunks(tensor.detach())):
        if index >= len(digests):
            return False
        raw = chunk.detach().to(device="cpu").contiguous().view(torch.uint8).numpy().tobytes()
        if hashlib.sha256(raw).digest() != digests[index]:
            return False
        count += 1
    return count == len(digests)


def _restore_runtime_tensor_backup(
        tensor: torch.Tensor, backup_path: Path, backup: Dict[str, object]) -> None:
    """Authenticate and restore a large aliased tensor from bounded raw chunks.

    Prevalidate the entire tensor's disk before-image before touching its
    destination. Recheck every chunk again immediately before its restore
    copy, so a change between verification and repair cannot be accepted.
    """
    if tuple(tensor.shape) != tuple(backup["shape"]) or tensor.dtype != backup["dtype"]:
        raise RuntimeError("runtime tensor changed shape or dtype during evaluation")
    digests = backup.get("chunk_sha256")
    if not isinstance(digests, tuple):
        raise RuntimeError("missing disk backup before-image digest")

    def read_verified_chunk(stream, chunk, index):
        byte_count = int(chunk.numel() * tensor.element_size())
        raw = bytearray(stream.read(byte_count))
        if len(raw) != byte_count:
            raise RuntimeError("truncated disk backup for runtime tensor")
        if index >= len(digests) or hashlib.sha256(raw).digest() != digests[index]:
            raise RuntimeError("disk backup before-image digest mismatch")
        return raw

    offset = int(backup["offset"])
    with backup_path.open("rb") as stream:
        stream.seek(offset)
        count = 0
        for index, (_selector, target_chunk) in enumerate(_runtime_tensor_chunks(tensor)):
            read_verified_chunk(stream, target_chunk, index)
            count += 1
        if count != len(digests):
            raise RuntimeError("disk backup before-image chunk count mismatch")
        stream.seek(offset)
        for index, (_selector, target_chunk) in enumerate(_runtime_tensor_chunks(tensor)):
            raw = read_verified_chunk(stream, target_chunk, index)
            source = torch.frombuffer(raw, dtype=torch.uint8).view(tensor.dtype)
            source = source.reshape(target_chunk.shape)
            with torch.no_grad():
                target_chunk.copy_(source.to(device=tensor.device))
            if not _runtime_tensor_bytes_equal(target_chunk.detach().to(device="cpu"), source):
                raise RuntimeError("disk-backed runtime tensor rollback verification failed")


class ExternalEvaluationBackupCache:
    """Reuse a byte-exact rollback file only for unchanged versioned tensors.

    External trainer only; ordinary live evaluation uses its original fresh
    snapshot. Every acquisition still captures small/volatile state and RNG;
    any version, identity, dtype or geometry change rebuilds the disk image.
    A cache is single-organism, single-thread, non-reentrant. Never shares
    a rollback file across live-training steps or an unknown object.
    """

    def __init__(self):
        self._entry = None
        self._active = False
        self._owner = None
        self.hits = self.misses = self.bytes_written = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._active:
            raise RuntimeError("Cannot close an active evaluation backup")
        if self._entry is not None:
            self._entry[0].cleanup()
            self._entry = None

    def acquire(self, owner, versions, *, verify_content=False):
        import weakref
        if self._active:
            raise RuntimeError("Nested/concurrent external evaluation cache")
        if self._owner is not None and self._owner() is not owner:
            raise ValueError("External evaluation cache bound to a different organism")
        self._owner = weakref.ref(owner)
        signature = {tid: (weakref.ref(t), v, tuple(t.shape), t.dtype,
                           t.device, t.stride(), t.storage_offset(),t.untyped_storage().data_ptr())
                     for tid, (t, v) in versions.items()}
        if self._entry is not None:
            directory, path, backups, old, size = self._entry
            same = (signature.keys() == old.keys()
                    and all(old[k][0]() is versions[k][0] and old[k][1:] == signature[k][1:]
                            for k in signature)
                    and path.is_file() and path.stat().st_size == size)
            if same and verify_content:
                # A non-versioned write before entry invalidates the previous
                # cache, but it does not authorize restoring that earlier
                # state over the owner's *current* before-image. Rebuild.
                same = all(tid in backups and _runtime_tensor_matches_backup(tensor, backups[tid])
                           for tid, (tensor, _) in versions.items())
            if same:
                self.hits += 1
                self._active = True
                return directory, path, backups
            self.close()
        directory = tempfile.TemporaryDirectory(prefix="ziwago_external_replay_")
        path = Path(directory.name) / "large_runtime_tensors.bin"
        try:
            backups = _write_runtime_tensor_backups(versions, path)
        except BaseException:
            directory.cleanup()
            raise
        size = path.stat().st_size
        self.bytes_written += size
        self.misses += 1
        self._entry = (directory, path, backups, signature, size)
        self._active = True
        return directory, path, backups

    def release(self, rollback_completed):
        if not self._active:
            raise RuntimeError("External evaluation cache released twice")
        self._active = False
        if not rollback_completed:
            # Evaluation context preserves the rollback artifact itself on
            # failure. Do not remove it or make it available for reuse.
            self._entry = None


@contextmanager
def _checkpoint_restore_transaction(organism):
    """Rollback the complete high-level checkpoint operation on any failure."""
    require_quiescent_prediction_credit(organism.spiking_language_loop, "checkpoint transaction")
    versions: Dict[int, Tuple[torch.Tensor, int]] = {}
    before = organism.export_runtime_state(reuse_tensors=True, versions=versions)
    backup_dir = tempfile.TemporaryDirectory(prefix="ziwago_checkpoint_rollback_") if versions else None
    backup_path = Path(backup_dir.name) / "runtime_tensors.bin" if backup_dir else None
    backups: Dict[int, Dict[str, object]] = {}
    if backup_path is not None:
        try:
            backups = _write_runtime_tensor_backups(versions, backup_path)
        except BaseException:
            backup_dir.cleanup()
            raise

    had_migrations = hasattr(organism, "restore_migrations")
    old_migrations = copy.deepcopy(getattr(organism, "restore_migrations", None))
    had_external_epoch = hasattr(organism, "external_scco_epoch")
    old_external_epoch = getattr(organism, "external_scco_epoch", None)
    try:
        yield
    except BaseException as restore_error:
        rollback_errors = []
        changed = [
            (tensor_id, tensor, expected)
            for tensor_id, (tensor, expected) in versions.items()
            if int(tensor._version) != expected
        ]
        if changed and backup_path is not None:
            for tensor_id, tensor, _expected in changed:
                try:
                    backup = backups.get(tensor_id)
                    if backup is None:
                        raise RuntimeError("checkpoint restore before-image is missing")
                    _restore_runtime_tensor_backup(tensor, backup_path, backup)
                except BaseException as exc:
                    rollback_errors.append(f"tensor[{tensor_id}]: {type(exc).__name__}: {exc}")
        try:
            # The before-image was already captured and large tensor owners were
            # repaired above, so avoid a second nested disk transaction here.
            # Only transaction-local receipts may be discarded: entry was quiescent.
            _PREDICTIONS.pop(organism.spiking_language_loop, None)
            organism._apply_runtime_state_snapshot(before, remove_missing_attributes=True)
            if had_migrations:
                organism.restore_migrations = old_migrations
            elif hasattr(organism, "restore_migrations"):
                delattr(organism, "restore_migrations")
            if had_external_epoch:
                organism.external_scco_epoch = old_external_epoch
        except BaseException as exc:
            rollback_errors.append(f"runtime tree: {type(exc).__name__}: {exc}")

        if rollback_errors:
            artifact = str(backup_path) if backup_path is not None else None
            organism._checkpoint_restore_failed = {
                "restore_error": f"{type(restore_error).__name__}: {restore_error}",
                "rollback_errors": rollback_errors,
                "recovery_artifact": artifact,
            }
            if backup_dir is not None:
                organism._checkpoint_restore_rollback_artifact = artifact
                backup_dir._finalizer.detach()
            note = f" Recovery before-image retained at {artifact}." if artifact else ""
            raise RuntimeError(
                "checkpoint restore failed and rollback was incomplete." + note
                + " " + "; ".join(rollback_errors)) from restore_error
        if backup_dir is not None:
            backup_dir.cleanup()
        raise
    else:
        if backup_dir is not None:
            backup_dir.cleanup()


def _validate_runtime_rng_state(rng_state: object) -> None:
    """Validate RNG snapshots using temporary generators before live restore."""
    import numpy as np

    if not isinstance(rng_state, dict):
        raise ValueError("Runtime snapshot is missing its RNG state")
    required = {"python", "torch", "cuda", "numpy"}
    if not required.issubset(rng_state):
        raise ValueError("Runtime snapshot has an incomplete RNG state")

    try:
        py_probe = random.Random(0)
        py_probe.setstate(load_runtime_tree(None, rng_state["python"]))
    except Exception as exc:
        raise ValueError("Runtime snapshot has an invalid Python RNG state") from exc

    torch_state = rng_state["torch"]
    if (not isinstance(torch_state, torch.Tensor) or torch_state.dtype != torch.uint8
            or torch_state.device.type != "cpu" or torch_state.ndim != 1
            or torch_state.layout != torch.strided):
        raise ValueError("Runtime snapshot has an invalid Torch RNG state")
    try:
        # Admit exactly the native receipt that torch.set_rng_state consumes,
        # not a silently converted device or dtype.
        torch.Generator(device="cpu").set_state(torch_state)
    except Exception as exc:
        raise ValueError("Runtime snapshot has an invalid Torch RNG state") from exc

    cuda_states = rng_state["cuda"]
    if not isinstance(cuda_states, list) or any(
            not isinstance(item, torch.Tensor) or item.dtype != torch.uint8
            or item.device.type != "cpu" or item.ndim != 1
            or item.layout != torch.strided for item in cuda_states):
        raise ValueError("Runtime snapshot has invalid CUDA RNG states")
    if cuda_states and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("Runtime CUDA RNG device count does not match this host")
        try:
            for device_index, state in enumerate(cuda_states):
                torch.Generator(device=f"cuda:{device_index}").set_state(state.detach().cpu())
        except Exception as exc:
            raise ValueError("Runtime snapshot has an invalid CUDA RNG state") from exc

    numpy_state = rng_state["numpy"]
    if not isinstance(numpy_state, dict):
        raise ValueError("Runtime snapshot has an invalid NumPy RNG state")
    keys = numpy_state.get("keys")
    pos, has_gauss = numpy_state.get("pos"), numpy_state.get("has_gauss")
    cached = numpy_state.get("cached_gaussian")
    try:
        cached_is_finite = type(cached) in (int, float) and math.isfinite(cached)
    except (TypeError, ValueError, OverflowError):
        cached_is_finite = False
    # The v19 exporter uses a signed int64 representation of the exact 624
    # MT19937 uint32 words. Validate their native domain *before* astype: a
    # malformed negative, overflowing or fractional receipt otherwise wraps
    # or truncates to a different stream while apparently restoring cleanly.
    if (numpy_state.get("name") != "MT19937"
            or not isinstance(keys, torch.Tensor) or keys.layout != torch.strided
            or keys.dtype != torch.int64 or keys.device.type != "cpu"
            or tuple(keys.shape) != (624,) or bool((keys < 0).any())
            or bool((keys > 2**32 - 1).any()) or type(pos) is not int
            or not 0 <= pos <= 624 or type(has_gauss) is not int
            or has_gauss not in (0, 1) or not cached_is_finite):
        raise ValueError("Runtime snapshot has an invalid NumPy RNG state")
    try:
        np_probe = np.random.RandomState(0)
        np_probe.set_state(("MT19937", keys.numpy().astype(np.uint32),
                            pos, has_gauss, cached))
    except Exception as exc:
        raise ValueError("Runtime snapshot has an invalid NumPy RNG state") from exc


def _evaluation_patch_plan(obj) -> Tuple[Tuple[str, str, object], ...]:
    """Cache read-only method patch metadata without evaluating properties."""
    cls = type(obj)
    cached = _EVALUATION_PATCH_PLAN_CACHE.get(cls)
    if cached is not None:
        return cached
    plan = []
    seen = set()
    for owner in cls.__mro__:
        for name, descriptor in vars(owner).items():
            if name in seen:
                continue
            seen.add(name)
            if name.startswith("__"):
                continue
            # Reading a property here can execute arbitrary code while merely
            # building the evaluation guard. Only bind actual method-like
            # descriptors after inspecting the class dictionary statically.
            if not (callable(descriptor)
                    or isinstance(descriptor, (staticmethod, classmethod))):
                continue
            # Cache by class only: instance-level overrides, mocks and
            # temporary evaluation wrappers do NOT define class signatures.
            # Bind the statically retrieved class descriptor directly.
            try:
                method = descriptor.__get__(obj, cls) if hasattr(descriptor, "__get__") else descriptor
            except (TypeError, AttributeError):
                continue
            if not callable(method):
                continue
            if name.startswith(_EVALUATION_MUTATORS):
                plan.append((name, "noop", None))
                continue
            try:
                signature = inspect.signature(method)
            except (TypeError, ValueError):
                continue
            parameters = signature.parameters
            has_learn = "learn" in parameters or any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values())
            if has_learn:
                plan.append((name, "learn_false", signature))
    cached = tuple(plan)
    _EVALUATION_PATCH_PLAN_CACHE[cls] = cached
    return cached


def _evaluation_instance_patch_plan(obj) -> Tuple[Tuple[str, str, object], ...]:
    """Apply temporary method-override metadata locally, never to class cache."""
    base = _evaluation_patch_plan(obj)
    local = {name: (action, signature) for name, action, signature in base}
    changed = False
    cls = type(obj)
    for name, method in vars(obj).items():
        if name.startswith("__") or (not callable(method) and name not in local):
            continue
        descriptor = inspect.getattr_static(cls, name, None)
        if not (callable(descriptor) or isinstance(descriptor, (staticmethod, classmethod))):
            continue
        if not callable(method):
            if name in local:
                local.pop(name)
                changed = True
            continue
        action = local.get(name, (None, None))[0]
        if name.startswith(_EVALUATION_MUTATORS):
            local[name] = ("noop", None)
            changed = True
            continue
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            if action == "learn_false":
                raise RuntimeError(f"Cannot verify evaluation learning gate of override {name}")
            continue
        explicit = "learn" in signature.parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD
                             for p in signature.parameters.values())
        # An explicit override learn parameter is a real gate. **kwargs
        # alone does not introduce a new learn parameter on a class method
        # that never had one (e.g. a wrapping Mock of _update_limbic).
        if explicit or (accepts_kwargs and action == "learn_false"):
            local[name] = ("learn_false", signature)
            changed = True
        elif action == "learn_false":
            raise RuntimeError(f"Evaluation override {name} removed its learning gate")
    return (tuple((name, action, signature) for name, (action, signature) in local.items())
            if changed else base)


from ziwago.cognition.language.syntax import BA44AttractorSyntaxBridge
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.app.data import TokenizedDialogPair

from ziwago.organism.dialog_streamer import (
    SixDialogCorporaStreamer,
    _bpe_tokenize_raw_pairs_worker,
)


def drop_legacy_shield_trace(payload: Dict[str, object]) -> Dict[str, object]:
    """Не материализовать legacy-трассу щита (семантика `magnitude_v1`).

    Старая трасса — матрица (d_dend, n_cols): 372.8 МБ на чекпоинте v19 и
    столько же приватной памяти при восстановлении. В новой семантике
    (`reinforcement_v2`) она всё равно СБРАСЫВАЕТСЯ при миграции (старая
    величина веса в новой семантике означала бы «заморожено по старому
    правилу»), поэтому копировать её в память бессмысленно: подменяем
    нулевым вектором на строку ДО восстановления.

    Итог: минус ~373 МБ приватной памяти на пике загрузки чекпоинта,
    семантика результата не меняется (трасса и так обнуляется).
    """
    report: Dict[str, object] = {"dropped": 0, "bytes_saved": 0, "migrations": []}

    def migrate_shield_state(state, path: str) -> bool:
        if not isinstance(state, dict):
            return False
        raw = state.get("u_slow")
        # Require the shield's own shape/config contract. A tensor named
        # `u_slow` in another module is not enough to identify this owner.
        required = {"d_dend", "n_cols", "lambda_cons", "kappa_shield"}
        if (not required.issubset(state) or not isinstance(raw, torch.Tensor)
                or raw.ndim != 2):
            return False
        semantics = state.get("u_slow_semantics", "magnitude_v1")
        if str(semantics) != "magnitude_v1":
            return False
        rows = int(state.get("d_dend", raw.shape[0]))
        old_shape = [int(size) for size in raw.shape]
        released_bytes = int(raw.numel() * raw.element_size())
        state["u_slow"] = torch.zeros((rows,), dtype=raw.dtype, device=raw.device)
        # The payload entry is already replaced; release this final local
        # reference before the rest of the migration report is assembled.
        del raw
        state["u_slow_semantics"] = "reinforcement_v2"
        state["u_slow_layout"] = "row_trace"
        state["last_migration"] = {
            "u_slow_semantics_from": "magnitude_v1",
            "u_slow_semantics_to": "reinforcement_v2",
            "u_slow_layout_from": "matrix",
            "u_slow_layout_to": "row_trace",
            "u_slow_shape_from": old_shape,
            "u_slow_shape_to": [rows],
            "u_slow_reset": True,
            "weights_changed": False,
        }
        report["dropped"] = int(report["dropped"]) + 1
        report["bytes_saved"] = int(report["bytes_saved"]) + released_bytes
        migrations = report["migrations"]
        if not isinstance(migrations, list):
            raise TypeError("migration report is corrupted")
        migrations.append({"path": path, **state["last_migration"]})
        return True

    def visit(node, path: str = "payload", owner_key: Optional[str] = None) -> None:
        if isinstance(node, dict):
            class_name = str(node.get("__object__", ""))
            attributes = node.get("attributes")
            if class_name.endswith(":FusiZenkeCascadeMetaplasticityShield"):
                if isinstance(attributes, dict) and migrate_shield_state(
                        attributes, f"{path}.attributes"):
                    return
            # Direct exported shield_state payloads use the same explicit schema.
            if owner_key in {"shield", "shield_state"} and migrate_shield_state(node, path):
                return
            for key, value in list(node.items()):
                visit(value, f"{path}.{key}", str(key))
        elif isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                visit(item, f"{path}[{index}]")

    visit(payload)
    return report


_REDUNDANT_RUNTIME_PAYLOAD_FIELDS = (
    "col_to_tok", "tok_to_col", "w_ca3_episode_links", "shield_state",
    "bank_router_state", "router_residual_bound", "vsa_encoder_state",
    "moe_cortex_state", "son_motor_state", "chemistry_state",
    "w_ba44_bridge", "son_w_basal", "son_w_apical", "w_stimulus_to_onset",
    "w_readout", "token_embed", "conversational_state", "spiking_language_state",
    "language_memory_records", "w_dend_out", "w_core_dend_out", "w_swr_dend_out",
    "w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience", "sdr_column_usage",
)


def release_redundant_runtime_payload_fields(payload: Dict[str, object]) -> Dict[str, int]:
    """Release flat legacy copies when the full runtime snapshot is authoritative.

    The positional/branch/episode fields used by ``apply_checkpoint_overlay`` are
    intentionally retained. This avoids dropping compatibility state while
    releasing other top-level aliases before restoration starts.
    """
    if not isinstance(payload.get("core_runtime_state"), dict):
        return {"fields": 0}
    removed = 0
    for key in _REDUNDANT_RUNTIME_PAYLOAD_FIELDS:
        if key in payload:
            del payload[key]
            removed += 1
    if removed:
        gc.collect()
    return {"fields": removed}


# ============================================================================
# 3. ОРГАНИЗМ С ЧИСТОЙ НЕЙРОННОЙ ГЕНЕРАЦИЕЙ ИЗ СИНАПСОВ + ПЕРЕКЛЮЧАТЕЛЬ N-ГРАММ (ON / OFF)
# ============================================================================
class ZiwagoPureSynapticDialogueOrganismV14:
    """v14-compatible core with v19 local cortical language learning.

    Tokens are synthesized from learned synapses and actual MoE activity. The
    separate language_memory_records ledger contains observed training pairs
    with provenance; it is not a sentence-retrieval decoding path. Grounding is
    verified independently of cortical confidence, and evaluation is read-only.
    """

    QUERY_PREPARATION_MODES = frozenset(("native", "legacy", "consistent", "addressed", "angle_control", "phase", "paired",
                                         "role_address", "native_theta", "role_address_theta",
                                         "role_address_adaptive", "role_address_theta_retry",
                                         "role_address_adaptive_retry"))

    eos_token_id = 50256

    CONTENT_STOP: frozenset = frozenset({
        "the", "a", "an", "to", "of", "in", "on", "is", "are", "was", "were",
        "and", "or", "for", "with", "that", "this", "it", "do", "can", "you",
        "what", "how", "why", "where", "when", "who", "tell", "me", "about",
        "am", "my", "has", "become", "now", "have", "been", "until", "into",
        "from", "yes", "one", "not", "but", "does", "he", "remind", "please", "fix",
    })

    PRONOUN_INVERSION: Dict[str, str] = {
        "i": "you",
        "i'm": "you are",
        "am": "are",
        "my": "your",
        "mine": "yours",
        "me": "you",
        "myself": "yourself",
    }

    @_preserve_constructor_rng
    def _materialize_pc_readout(self):
        if self.pc_readout is None:
            readout = PredictiveCodingCorticalReadout(
                vocab_size=50257, d_token=64, d_state=256,
                seed=getattr(self, "_pc_readout_seed", self.seed))
            device = self.moe_cortex.columns[0].pyr.v_s.device
            self.pc_readout = _move_runtime_tree(readout, device)
        return self.pc_readout

    def _materialize_onset_matrix(self, device=None):
        if self.w_stimulus_to_onset is None:
            generator = torch.Generator(device="cpu")
            state = getattr(self, "_onset_generator_state", None)
            if state is None:
                generator.manual_seed(int(self.seed) + 1401)
            else:
                generator.set_state(state.cpu())
            matrix = F.normalize(torch.randn(64, 50257, generator=generator), p=2, dim=0) * 0.1
            self.w_stimulus_to_onset = matrix.to(device=device) if device is not None else matrix
        return self.w_stimulus_to_onset

    def __init__(self, root: Path, workers: int = 32, cpu_threads: Optional[int] = None, seed: int = 42,
                 physiology_config=None, integration_config=None, *,
                 cortical_shape: Optional[Tuple[int, int]] = None,
                 speech_representation: str = "population",
                 collect_telemetry: bool = False):
        columns, width = (16, 1024) if cortical_shape is None else cortical_shape
        if speech_representation not in ("population", "coincidence"):
            raise ValueError("Unknown speech representation")
        if (type(columns) is not int or type(width) is not int
                or not 2 <= columns <= 16 or width < 32 or width % 32):
            raise ValueError("Expected 2..16 columns and a positive multiple of 32 neurons")
        if speech_representation == "coincidence" and width % 128:
            raise ValueError("Coincidence speech requires whole groups of 128 Mesh cells")
        # Thread count is process-wide.  Apply it only when the caller supplied
        # an explicit runtime setting; constructing an organism with defaults
        # must not silently reconfigure unrelated workloads in this process.
        if cpu_threads is not None:
            if isinstance(cpu_threads, bool) or int(cpu_threads) < 1:
                raise ValueError("cpu_threads must be a positive integer when specified")
            torch.set_num_threads(int(cpu_threads))
        torch.random.default_generator.manual_seed(seed)
        random.seed(seed)
        self.root = root
        self.seed = int(seed)
        self.collect_telemetry = bool(collect_telemetry)
        self._python_rng = random.Random(int(seed) + 1907)

        vocab_path = root / "data" / "gpt2" / "vocab.json"
        merges_path = root / "data" / "gpt2" / "merges.txt"
        _init_bpe_worker(str(vocab_path), str(merges_path))

        # 1. Стример всех 6 диалоговых корпусов в data/dialog/
        self.dialog_streamer = SixDialogCorporaStreamer(
            root=root, workers=workers, seed=int(seed) + 1402)

        # 2. VSA-BPE энкодер (50,257 токенов GPT-2) + 16 колонок MoE (16,384 нейрона) + 17-я колонка SON (1,024 нейрона)
        self.vsa_encoder = CompositionalVSABPEEncoder(
            vocab_path=str(vocab_path),
            merges_path=str(merges_path),
            n_base=2048,
            n_sdr=2048,
            n_modules=8,
            active_per_module=5,
            d_out=64,
            seed=seed,
        )
        self.moe_cortex = SparselyGatedCorticalMoE(
            n_columns=columns,
            neurons_per_column=width,
            n_in=64,
            n_branch_per_neuron=7,
            top_k_active=2,
            seed=seed,
            collect_telemetry=self.collect_telemetry,
        )
        self.son_column = SONReflectiveColumn(
            n_son_neurons=width,
            n_observed_columns=columns,
            d_vec=64,
            seed=seed + 1400,
        )

        # 3. Единый владелец химии (B.3): OrganismPhysiology создаётся ОДИН раз при
        # рождении и больше никогда не заменяется. integrated=True/False — конфигурация
        # контура (enable_integrated_organism), а не подмена объекта (потеря состояния).
        self.chemistry = OrganismPhysiology(self.moe_cortex.n_columns, cfg=physiology_config,
                                            chemistry_cfg=ChemistryCfg())

        # 4. Матричный декодер коры Predictive Coding [256, 50257] + Нелинейный Дендритный Плато-Декодер [8192, V_act] (для режима --ngrams off!)
        self._pc_readout_seed = int(seed)
        self.pc_readout = None
        self.dendritic_plateau_readout = DendriticPlateauMatrixReadout(
            d_vec=64, d_dend=8192, max_pos=int(self.language_position_window), seed=seed + 1405)
        self.use_ngrams: bool = False  # Чистая Матрица Дендритных Плато 8192 NMDA-ветвей по умолчанию (0% N-грамм!)
        self.dialogue_state = ConversationalDialogueState(d_vec=64)
        self.role_filler_binder = ThetaGammaRoleFillerBinder()
        self.last_ca3_top1_resonance: float = 1.0
        self.last_multi_hop_used: bool = False
        self.tokenizer_sha256: str = compute_tokenizer_sha256(vocab_path, merges_path)

        g = torch.Generator().manual_seed(seed + 1401)
        # Матрица инициации ответа (каким первым/вторым словом начать ответ на вектор стимула Q(A))
        self._onset_generator_state = g.get_state()
        self.w_stimulus_to_onset = None
        self.onset_pair_synapses: Dict[int, Dict[int, float]] = {}  # first_tok -> {second_tok: conductance}
        self.onset_pair_ctx_vec: Dict[Tuple[int, int], torch.Tensor] = {}

        # 5. Чисто синаптические проводимости переходов (БЕЗ хранения предложений или doc_uid!)
        self.synaptic_bigram_g: Dict[int, Dict[int, float]] = {}
        self.synaptic_trigram_g: Dict[Tuple[int, int], Dict[int, float]] = {}
        # Средний вектор вопроса Q(A) \in R^64, при котором данный синаптический переход получал дофаминовое подкрепление:
        self.synaptic_trigram_ctx: Dict[Tuple[int, int, int], torch.Tensor] = {}
        self.synaptic_fourgram_g: Dict[Tuple[int, int, int], Dict[int, float]] = {}

        # Построитель декодирования отдельных BPE-токенов
        with open(vocab_path, "r", encoding="utf-8") as vf:
            v_map = json.load(vf)
        self._id_to_token_raw: Dict[int, str] = {int(v): str(k) for k, v in v_map.items()}
        self._decoded_token_cache: Dict[int, str] = {}

        self._vec64_cache: Dict[int, torch.Tensor] = {}
        for bid in range(2048):
            self._vec64_cache[bid] = self.vsa_encoder.project_token_to_cortex(bid)

        # Синтаксический Мост Зоны Брока BA44 между аттракторами CA3 (Col0_SYNTAX_BA44 Syntax Bridge)
        self.ba44_syntax_bridge = BA44AttractorSyntaxBridge(d_vec=64, seed=seed + 1444)
        self.ba44_syntax_bridge.initialize_synaptic_connectors(
            encode_fn=self.encode_text,
            decode_fn=self.decode_token,
            get_vec64_fn=self.get_vec64,
            vocab_map=v_map,
        )
        self.ba44_syntax_enabled = True
        self.ba44_syntax_gain = float(self.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
        self.last_ba44_syntax_report: Dict[str, object] = {
            "enabled": self.ba44_syntax_enabled, "status": "idle"}
        self.last_ba44_syntax_trace: List[Dict[str, object]] = []
        self.last_token_evidence_trace = []
        self.last_chemistry_actuation: Dict[str, object] = {
            "enabled": bool(getattr(self, "neuromodulation_enabled", False)),
            "status": "idle",
        }

        self.total_pairs_trained: int = 0
        self.total_tokens_trained: int = 0
        self.cumulative_da_reward: float = 0.0
        speech_loop = SpikingLanguageLoop
        if speech_representation == "coincidence":
            from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
            speech_loop = CoincidenceLanguageLoop
        self.spiking_language_loop = speech_loop(
            self.moe_cortex, seed=seed + 19,
            collect_telemetry=self.collect_telemetry)
        self.spiking_language_loop.set_token_code_provider(self.vsa_encoder.encode_token_id)
        self.language_memory_records: List[Dict[str, object]] = []
        self._language_memory_record_index: Dict[str, int] = {}
        self._language_memory_indexed_count = 0
        self.external_grounding_verifier_fn = None
        self.learning_enabled = True
        self._evaluation_depth = 0
        self.dialogue_writes_enabled = True
        self.online_learning_enabled = True
        # User facts are not learned from ordinary chat unless the caller
        # explicitly opts in for this runtime.  These external policy fields
        # are intentionally excluded from checkpoint snapshots.
        self.external_online_learning_allowed = False
        self.external_online_learning_passes = 1
        self.temporal_codec = ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1, bins_per_gamma=81)
        self.temporal_mode = "normal"
        self.temporal_generator = torch.Generator().manual_seed(seed + 1901)
        self.last_temporal_report = {}

        # ── ЕДИНЫЙ КОНТУР (13.11.2026) ─────────────────────────────────────
        # Биология (таламус FO/HO, TRN, AST/GW, мета-голова, активная
        # критичность, интероцепция, лимбика, гиппокамп) — не отдельный
        # «режим v20», а часть организма С РОЖДЕНИЯ. Раньше было два контура
        # на одном субстрате: v19 шагал кору «голой»
        # (`moe_cortex.step(x_in=x, f_mod=1.0, learn=False)` — без таламуса,
        # без TRN, без пластичности в коре), а v20 — через IntegratedOrganism.
        # Теперь контур один и всегда биологический; версия чекпоинта
        # (v19/v20) различает только ФОРМАТ состояния, а не способ шагать.
        self.enable_integrated_organism(integration_config, physiology_config)
        # Freeze the initial chemical operating point before any concurrent
        # generation or evaluation can be the first caller of neuromodulation.
        self._neuromod_reference = dict(self._raw_neuromod_gains())

    def close(self) -> None:
        """Release owned corpus worker processes deterministically."""
        streamer = getattr(self, "dialog_streamer", None)
        close = getattr(streamer, "close", None)
        if callable(close):
            close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    @property
    def spiking_language(self):
        return self.spiking_language_loop

    def export_runtime_state(self, reuse_tensors: bool = False,
                           versions: Optional[Dict[int, Tuple[torch.Tensor, int]]] = None
                           ) -> Dict[str, object]:
        """Data-only full core snapshot for checkpoints and transactional evaluation.

        `reuse_tensors=True` — ЛЁГКИЙ снимок: большие матрицы не
        клонируются (в read-only оценке они не меняются), вместо клона
        пишется их счётчик версий в `versions`. Экономит ~9 ГБ RAM.
        """
        import numpy as np
        excluded = {"root", "dialog_streamer", "moe_cortex", "spiking_language_loop",
                     "restore_migrations", "_language_memory_record_index",
                     "_language_memory_indexed_count", "_python_rng",
                     "_decoded_token_cache"}
        core = {k: v for k, v in vars(self).items() if k not in excluded and not k.startswith("external_") and not callable(v)}
        np_state = np.random.get_state()
        dialog_streamer = getattr(self, "dialog_streamer", None)
        return {
            "runtime_version": 19,
            "core": export_runtime_tree(core, reuse_tensors=reuse_tensors,
                                      _versions=versions),
            # Кора и языковой контур — отдельные ветви дерева; без флага они
            # клонировались целиком (1.76 ГБ буферов обучения синапсов) и
            # «лёгкий» снимок стоил больше полного.
            "moe_cortex": self.moe_cortex.export_state_dict(
                reuse_tensors=reuse_tensors, versions=versions),
            "spiking_language_loop": self.spiking_language_loop.export_state_dict(
                reuse_tensors=reuse_tensors, versions=versions),
            "rng": {
                "python": export_runtime_tree(random.getstate()),
                "torch": torch.get_rng_state().clone(),
                "cuda": [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
                "numpy": {"name": np_state[0], "keys": torch.from_numpy(np_state[1].astype(np.int64)),
                          "pos": np_state[2], "has_gauss": np_state[3], "cached_gaussian": np_state[4]},
            },
            "bpe_cache": export_runtime_tree(_gpt2_mod._WORKER_CACHE),
            "dialog_streamer_state": (
                dialog_streamer.export_cursor_state()
                if callable(getattr(dialog_streamer, "export_cursor_state", None)) else None),
            "organism_python_rng": export_runtime_tree(
                self._ensure_local_python_rng().getstate()),
        }

    def load_runtime_state(self, state: Dict[str, object],
                           remove_missing_attributes: bool = False, *,
                           _transactional: bool = True,
                           mmap_backed: bool = False,
                           checkpoint_mmap: bool = False) -> None:
        require_quiescent_prediction_credit(self.spiking_language_loop, "runtime state restore")
        self._validate_runtime_state_snapshot(state)
        if not _transactional or int(getattr(self, "_evaluation_depth", 0)) > 0:
            self._apply_runtime_state_snapshot(state, remove_missing_attributes,
                                               mmap_backed=mmap_backed,
                                               checkpoint_mmap=checkpoint_mmap)
            return

        # Keep a lightweight before-image: tensors >= 1 MiB alias the live owner
        # and are streamed to disk in bounded chunks; smaller state is cloned by
        # export_runtime_state. This avoids holding a second full organism in RAM.
        versions: Dict[int, Tuple[torch.Tensor, int]] = {}
        rollback_snapshot = self.export_runtime_state(reuse_tensors=True, versions=versions)
        backup_dir = tempfile.TemporaryDirectory(prefix="ziwago_restore_rollback_") if versions else None
        backup_path = Path(backup_dir.name) / "runtime_tensors.bin" if backup_dir else None
        backups: Dict[int, Dict[str, object]] = {}
        try:
            if versions and backup_path is not None:
                backups = _write_runtime_tensor_backups(versions, backup_path)
        except BaseException:
            if backup_dir is not None:
                backup_dir.cleanup()
            raise

        external_epoch_present = hasattr(self, "external_scco_epoch")
        previous_external_epoch = getattr(self, "external_scco_epoch", None)
        try:
            self._apply_runtime_state_snapshot(state, remove_missing_attributes,
                                               mmap_backed=mmap_backed,
                                               checkpoint_mmap=checkpoint_mmap)
        except BaseException as restore_error:
            rollback_errors = []
            if backup_path is not None:
                for tensor_id, (tensor, _version) in versions.items():
                    backup = backups.get(tensor_id)
                    try:
                        if backup is None:
                            raise RuntimeError("runtime tensor before-image is missing")
                        _restore_runtime_tensor_backup(tensor, backup_path, backup)
                    except BaseException as exc:
                        rollback_errors.append(
                            f"tensor[{tensor_id}]: {type(exc).__name__}: {exc}")
            try:
                # Entry was quiescent; a failed restore may create transient credit.
                _PREDICTIONS.pop(self.spiking_language_loop, None)
                self._apply_runtime_state_snapshot(rollback_snapshot, True)
                if external_epoch_present:
                    self.external_scco_epoch = previous_external_epoch
            except BaseException as exc:
                rollback_errors.append(f"runtime tree: {type(exc).__name__}: {exc}")

            if rollback_errors:
                artifact = str(backup_path) if backup_path is not None else None
                self._runtime_restore_failed = {
                    "restore_error": f"{type(restore_error).__name__}: {restore_error}",
                    "rollback_errors": rollback_errors,
                    "recovery_artifact": artifact,
                }
                if backup_dir is not None:
                    self._runtime_restore_rollback_artifact = artifact
                    backup_dir._finalizer.detach()
                note = f" Recovery before-image retained at {artifact}." if artifact else ""
                raise RuntimeError(
                    "runtime restore failed and rollback was incomplete."
                    + note + " " + "; ".join(rollback_errors)) from restore_error
            if backup_dir is not None:
                backup_dir.cleanup()
            raise
        else:
            if backup_dir is not None:
                backup_dir.cleanup()

    def _validate_runtime_state_snapshot(self, state: Dict[str, object]) -> None:
        if not isinstance(state, dict):
            raise TypeError("Runtime snapshot must be a mapping")
        if state.get("runtime_version") != 19:
            raise ValueError("Unsupported core runtime snapshot")
        core_state = state.get("core")
        moe_state = state.get("moe_cortex")
        language_state = state.get("spiking_language_loop")
        if not isinstance(core_state, dict):
            raise ValueError("Runtime snapshot is missing its core tree")
        if not isinstance(moe_state, dict) or not isinstance(moe_state.get("state"), dict):
            raise ValueError("Runtime snapshot is missing its complete cortical tree")
        if not isinstance(language_state, dict):
            raise ValueError("Runtime snapshot is missing its language state")
        try:
            int(moe_state.get("runtime_version", 1))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Runtime snapshot has an invalid cortical version") from exc

        # Validate all encoded object tags/references and process-global RNG
        # states before copying any incoming tensor into the live organism.
        validate_runtime_tree_data(core_state)
        validate_runtime_tree_data(moe_state["state"])
        validate_runtime_tree_data(state.get("bpe_cache"))
        _validate_runtime_rng_state(state.get("rng"))
        organism_rng = state.get("organism_python_rng")
        if organism_rng is not None:
            try:
                random.Random().setstate(load_runtime_tree(None, organism_rng))
            except Exception as exc:
                raise ValueError("Runtime snapshot has an invalid organism RNG state") from exc
        self.spiking_language_loop.validate_state_dict(language_state)
        streamer_state = state.get("dialog_streamer_state")
        dialog_streamer = getattr(self, "dialog_streamer", None)
        cursor_validator = getattr(dialog_streamer, "validate_cursor_state", None)
        if (isinstance(streamer_state, dict) and callable(cursor_validator)):
            cursor_validator(streamer_state)

    def _apply_runtime_state_snapshot(self, state: Dict[str, object],
                                      remove_missing_attributes: bool = False, *,
                                      mmap_backed: bool = False,
                                      checkpoint_mmap: bool = False) -> None:
        import numpy as np
        core_state = state["core"]
        excluded = {"root", "dialog_streamer", "moe_cortex", "spiking_language_loop",
                     "restore_migrations", "_language_memory_record_index",
                     "_language_memory_indexed_count", "_python_rng",
                     "_decoded_token_cache"}
        # A legacy checkpoint is only a partial description of today's object.
        # Preserve constructor-created fields unless this is an exact in-process
        # rollback; strict deletion is reserved for that explicit mode.
        for key, value in list(vars(self).items()):
            if (key not in core_state and (key.startswith("_last_") or remove_missing_attributes)
                    and key not in excluded
                    and not key.startswith("external_") and not callable(value)):
                delattr(self, key)
        generator_memo = {}
        memo = {_RUNTIME_GENERATOR_MEMO: generator_memo}
        # Prepare the entire core tree before restoring individual roots.
        _prepare_overlap_safe_sources(
            {key: getattr(self, key, None) for key in core_state}, core_state, memo)
        for key, val in core_state.items():
            setattr(self, key, load_runtime_tree(
                getattr(self, key, None), val, memo, _reuse_current_tensors=True,
                _remove_missing_attributes=remove_missing_attributes,
                _adopt_checkpoint_tensors=mmap_backed,
                _copy_checkpoint_tensors=checkpoint_mmap))
        if "language_memory_records" in core_state or remove_missing_attributes:
            self._rebuild_language_memory_record_index()
        token_cache = getattr(self, "_decoded_token_cache", None)
        if isinstance(token_cache, dict):
            token_cache.clear()
        if hasattr(self, "dendritic_plateau_readout"):
            router = getattr(self.dendritic_plateau_readout, "bank_router", None)
            if router is not None and not hasattr(router, "prune_threshold"):
                router.prune_threshold = 1e-4
        self.moe_cortex.load_state_dict(
            state["moe_cortex"], remove_missing_attributes=remove_missing_attributes,
            adopt_checkpoint_tensors=mmap_backed,
            copy_checkpoint_tensors=checkpoint_mmap, generator_memo=generator_memo)
        self.spiking_language_loop.load_state_dict(
            state["spiking_language_loop"], remove_missing_attributes=remove_missing_attributes,
            copy_checkpoint_tensors=checkpoint_mmap, generator_memo=generator_memo)
        self.spiking_language_loop.moe_cortex = self.moe_cortex
        rng = state["rng"]
        random.setstate(load_runtime_tree(None, rng["python"]))
        organism_rng = state.get("organism_python_rng")
        if organism_rng is not None:
            self._ensure_local_python_rng().setstate(load_runtime_tree(None, organism_rng))
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng["cuda"]:
            torch.cuda.set_rng_state_all(rng["cuda"])
        ns = rng["numpy"]
        np.random.set_state((ns["name"], ns["keys"].cpu().numpy().astype(np.uint32),
                             ns["pos"], ns["has_gauss"], ns["cached_gaussian"]))
        cache = load_runtime_tree(_gpt2_mod._WORKER_CACHE, state["bpe_cache"])
        _gpt2_mod._WORKER_CACHE.clear()
        _gpt2_mod._WORKER_CACHE.update(cache)
        streamer_state = state.get("dialog_streamer_state")
        dialog_streamer = getattr(self, "dialog_streamer", None)
        if (isinstance(streamer_state, dict)
                and callable(getattr(dialog_streamer, "load_cursor_state", None))):
            dialog_streamer.load_cursor_state(streamer_state)
        # Invalidate external branch observers only after the runtime commit has
        # completed. A late state/cursor restore failure must not publish a new
        # generation of the owner while its state is only partially restored.
        if hasattr(self, "external_scco_epoch"):
            self.external_scco_epoch += 1

    @staticmethod
    def _language_son_dynamic_paths(include_reservoir: bool = False) -> Tuple[Tuple[str, ...], ...]:
        """Mutable SON paths; fixed MetaHead reservoir tensors are full-snapshot only."""
        if include_reservoir:
            return _LANGUAGE_SON_DYNAMIC_PATHS_BASE + _LANGUAGE_SON_DYNAMIC_PATHS_RESERVOIR
        return _LANGUAGE_SON_DYNAMIC_PATHS_BASE

    def export_language_branch_overlay(self) -> Dict[str, object]:
        """Save only state that a selected token branch changes after scoring.

        The cortical/memory state after token distribution is common to every
        candidate. Candidate-side FO boundary state, SON reflection, and arcuate
        counter are branch-local, so beam children can share the common snapshot
        by reference while retaining their own next-tick boundary event.
        """
        overlay = {
            "runtime_version": 2,
            "core": export_runtime_paths(self, [("last_arcuate_token_injections",)]),
            "son_column": export_runtime_paths(
                self.son_column, self._language_son_dynamic_paths()),
        }
        if hasattr(self, "life"):
            overlay["life"] = export_runtime_paths(self.life, [("fo",)])
        return overlay

    def fork_language_branch_state(self, shared_state: Dict[str, object]) -> Dict[str, object]:
        """Attach a compact branch-local overlay to a shared post-distribution state."""
        return {
            "beam_fork_version": 1,
            "shared_state": shared_state,
            "overlay": self.export_language_branch_overlay(),
        }

    def load_language_branch_state(self, state: Dict[str, object]) -> None:
        """Restore a full state or a shared snapshot plus its branch-local overlay."""
        if state.get("beam_fork_version") != 1:
            self.load_language_dynamic_state(state)
            return
        shared_state = state.get("shared_state")
        overlay = state.get("overlay")
        if not isinstance(shared_state, dict) or not isinstance(overlay, dict):
            raise ValueError("Invalid language beam fork state")
        if overlay.get("runtime_version") not in (1, 2):
            raise ValueError("Unsupported language beam overlay")
        self.load_language_dynamic_state(shared_state)
        load_runtime_paths(self, overlay["core"], reuse_current_tensors=True)
        load_runtime_paths(self.son_column, overlay["son_column"], reuse_current_tensors=True)
        if overlay.get("runtime_version") >= 2 and "life" in overlay:
            load_runtime_paths(self.life, overlay["life"], reuse_current_tensors=True)

    def _restore_selected_beam_state(self, best_idx: int,
                                     beam_dynamic_states: Dict[int, Dict[str, object]]) -> bool:
        """Commit the chosen branch's dynamic state after VTE selection."""
        selected = beam_dynamic_states.get(int(best_idx))
        if selected is None:
            return False
        # Selection is performed *after* candidate snapshots are taken. Keep
        # its entire receipt, not merely the counter, when committing the
        # historical candidate state. Ordinary branch restores still restore
        # its own receipt, including exceptional generation rollback.
        selection_receipt = export_runtime_paths(
            self.son_column, _LANGUAGE_SON_VTE_RECEIPT_PATHS)
        self.load_language_branch_state(selected)
        load_runtime_paths(self.son_column, selection_receipt,
                           reuse_current_tensors=True)
        return True

    def _commit_continuation_beam(self, beam: Dict[str, object]) -> List[int]:
        """Commit the chosen continuation trajectory and return its tokens."""
        token_ids = list(beam.get("out_ids", []))
        # An EOS-only continuation still advanced clocks and made a decision.
        if not token_ids and "dynamic_state" not in beam:
            return []
        dynamic_state = beam.get("dynamic_state")
        if not isinstance(dynamic_state, dict):
            raise ValueError("continuation beam is missing its dynamic state")
        self.load_language_branch_state(dynamic_state)
        evidence_trace = beam.get("evidence_trace")
        if isinstance(evidence_trace, list):
            self._commit_token_evidence_trace(evidence_trace)
        else:
            self._mark_token_evidence_committed()
        return token_ids

    def _token_decision_record(
        self, ledger: Dict[str, object], *, selected_token_id: Optional[int], branch_token_ids: List[int],
        status: str, surface_token_ids: Optional[List[int]] = None,
    ) -> Dict[str, object]:
        """Create a branch-owned evidence record without mutating sibling telemetry."""
        record = copy.deepcopy(ledger)
        record["decision"] = {
            "status": str(status),
            "selected_token_id": (None if selected_token_id is None
                                  else int(selected_token_id)),
            "branch_token_ids": [int(token) for token in branch_token_ids],
            "surface_token_ids": [int(token) for token in (surface_token_ids or [])],
            "committed": False,
        }
        return record

    def _mark_token_evidence_committed(self) -> None:
        """Mark the restored selected trajectory, leaving speculative siblings uncommitted."""
        trace = getattr(self, "last_token_evidence_trace", None)
        if not isinstance(trace, list):
            return
        for ledger in trace:
            if not isinstance(ledger, dict):
                continue
            decision = ledger.get("decision")
            if isinstance(decision, dict) and decision.get("selected_token_id") is not None:
                decision["committed"] = True

    def _commit_token_evidence_trace(self, records: List[Dict[str, object]]) -> None:
        """Publish the selected branch's evidence and its matching latest telemetry."""
        self.last_token_evidence_trace = copy.deepcopy(records[-512:])
        self._mark_token_evidence_committed()
        if self.last_token_evidence_trace:
            latest = self.last_token_evidence_trace[-1]
            if isinstance(getattr(self, "last_chemistry_actuation", None), dict):
                self.last_chemistry_actuation["evidence_ledger"] = latest
            tdr_report = latest.get("tdr")
            if isinstance(tdr_report, dict):
                self._last_tdr_report = copy.deepcopy(tdr_report)

    def export_language_dynamic_state(
        self, include_synapse_matrices: bool = True, *, include_evidence_trace: bool = True,
    ) -> Dict[str, object]:
        import numpy as np
        np_state = np.random.get_state()
        son_paths = self._language_son_dynamic_paths(include_reservoir=True)
        organism_paths = [
            ("life",), ("chemistry",),
            ("son_column", "ast"), ("son_column", "organism_reflection"),
            # These are lazily materialized by active ticks and therefore need
            # explicit missing-value sentinels in a rollback snapshot.
            ("life", "hippo", "episodic", "_ach"),
            ("son_column", "ast", "prediction"),
        ]
        organism_state = None
        if hasattr(self, "life"):
            life = self.life
            snapshot_life = life
            hippo = getattr(life, "hippo", None)
            episodic = getattr(hippo, "episodic", None)
            if episodic is not None and hasattr(episodic, "vsa_dht"):
                snapshot_life = copy.copy(life)
                snapshot_hippo = copy.copy(hippo)
                snapshot_episodic = copy.copy(episodic)
                # The VSA episode index is read-only during inference; beam snapshots
                # must not clone its corpus-sized Python maps for every candidate.
                del snapshot_episodic.vsa_dht
                snapshot_hippo.episodic = snapshot_episodic
                snapshot_life.hippo = snapshot_hippo
            organism_values = [
                snapshot_life, self.chemistry,
                self.son_column.ast,
                getattr(self.son_column, "organism_reflection",
                        {"__runtime_path_missing__": True}),
                getattr(getattr(getattr(snapshot_life, "hippo", None), "episodic", None),
                        "_ach", {"__runtime_path_missing__": True}),
                getattr(self.son_column.ast, "prediction",
                        {"__runtime_path_missing__": True}),
            ]
            organism_state = {
                "runtime_version": 1,
                "paths": organism_paths,
                "values": export_runtime_tree(organism_values),
            }
        core_paths = [(name,) for name in (
            "last_cortical_trajectory_trace", "last_reafferent_stranger_interventions",
            "last_arcuate_token_injections", "last_temporal_report", "temporal_generator",
        )]
        # These token-step receipts belong to the same causal branch as
        # its physical state and selected evidence ledger. Leaving them at
        # the last explored sibling misreports syntax, conflict and memory
        # context for the actual VTE winner (even on a successful decode).
        # Explicit missing sentinels also prevent a speculative search from
        # materializing previously absent diagnostic fields on its owner.
        core_paths.extend((name,) for name in (
            "_last_ba44_syntax_context", "_last_ba44_syntax_state",
            "last_ba44_syntax_report", "_last_mesh_context",
            "_last_pool_c_meta", "_last_tdr_report",
            "last_chemistry_actuation", "_language_last_conflict",
            "_language_last_episode_conflict", "_language_last_apical_gate",
            "_language_conflict_streak", "_language_abstain_requested",
        ))
        core_paths.extend(("dendritic_plateau_readout", name) for name in (
            "last_sparse_rows", "last_ca3_no_match",
        ))
        core_snapshot_owner = self
        if include_evidence_trace:
            core_paths.append(("last_token_evidence_trace",))
        else:
            chemistry_receipt = getattr(self, "last_chemistry_actuation", None)
            if isinstance(chemistry_receipt, dict) and "evidence_ledger" in chemistry_receipt:
                # The beam already owns its bounded evidence_trace separately.
                # Compact forks retain only its current chemistry/context
                # receipt; publication reattaches the selected ledger via
                # _commit_token_evidence_trace. Never clone the ledger per fork.
                core_snapshot_owner = copy.copy(self)
                core_snapshot_owner.last_chemistry_actuation = {
                    key: value for key, value in chemistry_receipt.items()
                    if key != "evidence_ledger"
                }
        return {
            "runtime_version": 19,
            "core": export_runtime_paths(core_snapshot_owner, core_paths),
            "moe_cortex": self.moe_cortex.export_dynamic_state_dict(include_synapse_matrices),
            "spiking_language_loop": self.spiking_language_loop.export_dynamic_state_dict(),
            "son_column": export_runtime_paths(self.son_column, son_paths),
            "organism": organism_state,
            "temporal_codec": export_runtime_paths(self.temporal_codec, [
                ("last_encode_report",), ("last_decode_report",),
            ]),
            "rng": {
                "python": export_runtime_tree(random.getstate()),
                "torch": torch.get_rng_state().clone(),
                "cuda": [s.clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
                "numpy": {"name": np_state[0], "keys": torch.from_numpy(np_state[1].astype(np.int64)),
                          "pos": np_state[2], "has_gauss": np_state[3], "cached_gaussian": np_state[4]},
            },
            "organism_python_rng": export_runtime_tree(
                self._ensure_local_python_rng().getstate()),
        }

    def load_language_dynamic_state(self, state: Dict[str, object]) -> None:
        require_quiescent_prediction_credit(self.spiking_language_loop, "language dynamic state restore")
        import numpy as np
        if not isinstance(state, dict) or state.get("runtime_version") != 19:
            raise ValueError("Unsupported language dynamic snapshot")
        # Selective beam restores previously validated only the local Python
        # RNG. A malformed global receipt could fail after cortical/SON state
        # and the observer epoch had already been changed. Admission is pure
        # and must precede all trajectory transitions.
        _validate_runtime_rng_state(state.get("rng"))
        organism_rng = None
        if state.get("organism_python_rng") is not None:
            try:
                organism_rng = load_runtime_tree(None, state["organism_python_rng"])
                random.Random().setstate(organism_rng)
            except Exception as exc:
                raise ValueError("Language branch has invalid organism RNG state") from exc
        # A language snapshot can replace host trajectory state without
        # replacing the Python owner objects or changing their clocks. Retire
        # external causal observers before any such state transition.
        if hasattr(self, "external_scco_epoch"):
            self.external_scco_epoch += 1
        generator_memo = {}
        load_runtime_paths(self, state["core"], reuse_current_tensors=True, generator_memo=generator_memo)
        self.moe_cortex.load_dynamic_state_dict(state["moe_cortex"], generator_memo=generator_memo)
        self.spiking_language_loop.load_dynamic_state_dict(state["spiking_language_loop"], generator_memo=generator_memo)
        load_runtime_paths(self.son_column, state["son_column"], reuse_current_tensors=True, generator_memo=generator_memo)
        if state.get("organism") is not None:
            load_runtime_paths(self, state["organism"], reuse_current_tensors=True, generator_memo=generator_memo)
        load_runtime_paths(self.temporal_codec, state["temporal_codec"], reuse_current_tensors=True, generator_memo=generator_memo)
        rng = state["rng"]
        random.setstate(load_runtime_tree(None, rng["python"]))
        torch.set_rng_state(rng["torch"])
        if torch.cuda.is_available() and rng["cuda"]:
            torch.cuda.set_rng_state_all(rng["cuda"])
        ns = rng["numpy"]
        np.random.set_state((ns["name"], ns["keys"].cpu().numpy().astype(np.uint32),
                             ns["pos"], ns["has_gauss"], ns["cached_gaussian"]))
        if organism_rng is not None:
            self._ensure_local_python_rng().setstate(organism_rng)

    @contextmanager
    def evaluation_context(self, *, external_backup_cache=None, strict_content=False):
        """Read-only evaluation, including nested contexts and exceptional exits.

        Suppress local plasticity and evidence/role writes *during* evaluation;
        restore all dynamic compartments, telemetry, caches and RNG afterwards.
        Pending single-use prediction credit cannot cross this transaction.
        Optional strict_content also hashes all large aliased before-images to
        detect non-versioned storage writes, trading bandwidth for evidence.
        It requires a single isolated owner; concurrent writes are unsupported.
        """
        if type(strict_content) is not bool:
            raise TypeError("strict_content must be a bool")
        # Pending forward receipts are intentionally not serialized. Restoring
        # runtime state clears them, even on a no-op evaluation. Refuse before
        # taking a snapshot rather than silently destroying live credit or
        # trying to reattach a receipt to potentially different tensor owners.
        if self.spiking_language_loop in _PREDICTIONS:
            raise RuntimeError("Consume outstanding SLL prediction credit before evaluation_context")
        # ЛЁГКИЙ снимок: большие матрицы не клонируются (в оценке
        # пластичность выключена), их неизменность проверяется по
        # счётчикам версий. Полный клон дерева стоил ~9 ГБ RAM.
        versions: Dict[int, Tuple[torch.Tensor, int]] = {}
        snapshot = self.export_runtime_state(reuse_tensors=True, versions=versions)
        backup_dir = None
        backup_path = None
        large_tensor_backups: Dict[int, Dict[str, object]] = {}
        if versions and external_backup_cache is not None:
            if not isinstance(external_backup_cache, ExternalEvaluationBackupCache):
                raise TypeError("Invalid external evaluation cache")
            if strict_content:
                backup_dir, backup_path, large_tensor_backups = external_backup_cache.acquire(
                    self, versions, verify_content=True)
            else:
                backup_dir, backup_path, large_tensor_backups = external_backup_cache.acquire(self, versions)
        elif versions:
            backup_dir = tempfile.TemporaryDirectory(prefix="ziwago_eval_rollback_")
            backup_path = Path(backup_dir.name) / "large_runtime_tensors.bin"
            try:
                large_tensor_backups = _write_runtime_tensor_backups(versions, backup_path)
            except BaseException:
                backup_dir.cleanup()
                raise
        version_paths: Dict[int, str] = {}
        pending_tensor_ids = set(versions)
        visited_snapshot_nodes = set()

        def locate_versioned_tensors(value, path="$runtime"):
            if not pending_tensor_ids:
                return
            if isinstance(value, torch.Tensor):
                tensor_id = id(value)
                if tensor_id in pending_tensor_ids:
                    version_paths[tensor_id] = path
                    pending_tensor_ids.remove(tensor_id)
                return
            if isinstance(value, dict):
                node_id = id(value)
                if node_id in visited_snapshot_nodes:
                    return
                visited_snapshot_nodes.add(node_id)
                for key, child in value.items():
                    locate_versioned_tensors(child, f"{path}.{key}")
                return
            if isinstance(value, (list, tuple)):
                node_id = id(value)
                if node_id in visited_snapshot_nodes:
                    return
                visited_snapshot_nodes.add(node_id)
                for index, child in enumerate(value):
                    locate_versioned_tensors(child, f"{path}[{index}]")

        locate_versioned_tensors(snapshot)
        rollback_completed = False
        rollback_artifact_preserved = False
        patched = []
        visited = set()
        def disable(obj):
            if id(obj) in visited:
                return
            visited.add(id(obj))
            if isinstance(obj, dict):
                for child in obj.values():
                    disable(child)
                return
            if isinstance(obj, (list, tuple)):
                for child in obj:
                    disable(child)
                return
            if not hasattr(obj, "__dict__") or isinstance(obj, torch.Tensor):
                return
            module = type(obj).__module__
            if not (module.startswith("ziwago.") or module.startswith("train_ziwago_")):
                return
            for child in list(vars(obj).values()):
                if not callable(child):
                    disable(child)
            if hasattr(obj, "learning_enabled"):
                obj.learning_enabled = False
            # Intrinsic Triesch plasticity and routing homeostasis have no learn
            # argument in the legacy neuron/router APIs; freeze their learned buffers.
            frozen = ()
            step_name = "step"
            if type(obj).__name__ == "USNeuronPool":
                # Keep the learned membrane gain fixed, but let the fast
                # physiological rate controller (r_ip/theta_base) settle
                # within this read-only rollout. The enclosing runtime
                # snapshot restores it after evaluation, so separate cases
                # still start from identical organism state.
                frozen = ("ip_gain",)
            elif type(obj).__name__ == "MetaHead":
                frozen = ("w_out", "b_out", "elig", "gw_centroid")
            elif isinstance(obj, SparselyGatedCorticalMoE):
                frozen = ("homeostatic_expert_theta",)
                step_name = "route_top_k_columns"
            # Inspect the original methods before installing the read-only
            # wrapper below. The wrapper's **kwargs signature can otherwise
            # make the planner inject learn=False into route_top_k_columns(),
            # whose API has no learn parameter.
            plan = _evaluation_instance_patch_plan(obj)
            if frozen:
                original = getattr(obj, step_name)
                had_instance = step_name in vars(obj)
                patched.append((obj, step_name, had_instance, vars(obj).get(step_name)))

                def read_only_step(*args, _obj=obj, _original=original, _frozen=frozen, **kwargs):
                    saved = {k: getattr(_obj, k).clone() for k in _frozen if hasattr(_obj, k)}
                    try:
                        return _original(*args, **kwargs)
                    finally:
                        for k, val in saved.items():
                            setattr(_obj, k, val)

                setattr(obj, step_name, read_only_step)
            for name, action, signature in plan:
                if action == "noop":
                    had_instance = name in vars(obj)
                    previous = vars(obj).get(name)
                    patched.append((obj, name, had_instance, previous))
                    setattr(obj, name, lambda *args, **kwargs: None)
                elif action == "learn_false":
                    method = getattr(obj, name)
                    if not callable(method):
                        continue
                    had_instance = name in vars(obj)
                    previous = vars(obj).get(name)
                    patched.append((obj, name, had_instance, previous))

                    def no_learning_call(*args, _method=method, _signature=signature, **kwargs):
                        bound = _signature.bind_partial(*args, **kwargs)
                        if "learn" in _signature.parameters:
                            bound.arguments["learn"] = False
                        else:
                            kwargs_name = next(
                                parameter.name
                                for parameter in _signature.parameters.values()
                                if parameter.kind == inspect.Parameter.VAR_KEYWORD)
                            call_kwargs = dict(bound.arguments.get(kwargs_name, {}))
                            call_kwargs["learn"] = False
                            bound.arguments[kwargs_name] = call_kwargs
                        return _method(*bound.args, **bound.kwargs)

                    setattr(obj, name, no_learning_call)

        try:
            # Traverse components, not the core methods (training's guarded return contract remains intact).
            for key, component in list(vars(self).items()):
                if key not in ("dialog_streamer", "root") and not callable(component):
                    disable(component)
            self.learning_enabled = False
            self._evaluation_depth = getattr(self, "_evaluation_depth", 0) + 1
            with torch.no_grad():
                yield self
        finally:
            try:
                for obj, name, had_instance, previous in reversed(patched):
                    if had_instance:
                        setattr(obj, name, previous)
                    else:
                        delattr(obj, name)
                # Check before restore so a write cannot be mistaken for a version
                # bump caused by rollback copies. The in-memory light snapshot
                # aliases large tensors, so changed ones need their disk backup.
                changed_before_restore = []
                for tid, (tensor, expected) in versions.items():
                    observed = int(tensor._version)
                    if observed != expected:
                        changed_before_restore.append((tid, tensor, expected, observed))
                    elif strict_content:
                        backup = large_tensor_backups.get(tid)
                        # If content cannot be checked, use the same fail-closed
                        # authenticated repair path; it retains the artifact if
                        # metadata or bytes cannot be trusted.
                        if backup is None or not _runtime_tensor_matches_backup(tensor, backup):
                            changed_before_restore.append((tid, tensor, expected, observed))
                # Restore aliased source tensors before rebuilding the object
                # graph. A writer may have both mutated the old tensor and
                # rebound its attribute to a new tensor; loading the light
                # snapshot first would copy the mutated source into that new
                # live owner, after which repairing only the old source is too
                # late.
                if changed_before_restore:
                    restore_errors = []
                    for tid, tensor, _expected, _observed in changed_before_restore:
                        try:
                            backup = large_tensor_backups.get(tid)
                            if backup is None or backup_path is None:
                                raise RuntimeError("disk backup is missing")
                            _restore_runtime_tensor_backup(tensor, backup_path, backup)
                        except Exception as exc:  # noqa: BLE001
                            restore_errors.append(
                                f"{version_paths.get(tid, '<path unavailable>')}: "
                                f"{type(exc).__name__}: {exc}")
                    if restore_errors:
                        self._evaluation_restore_failed = {
                            "error": "; ".join(restore_errors),
                            "rollback_artifact": str(backup_path) if backup_path is not None else None,
                            "large_tensor_sources_repaired": False,
                        }
                        raise RuntimeError(
                            "read-only evaluation mutated aliased large tensor(s); "
                            "source repair failed before runtime restore: "
                            + "; ".join(restore_errors))
                try:
                    # Evaluation began without credit; any receipt created inside
                    # the transaction is transient and cannot cross rollback.
                    _PREDICTIONS.pop(self.spiking_language_loop, None)
                    self.load_runtime_state(snapshot, remove_missing_attributes=True)
                    rollback_completed = True
                except BaseException as exc:
                    artifact = str(backup_path) if backup_path is not None else None
                    self._evaluation_restore_failed = {
                        "error": f"{type(exc).__name__}: {exc}",
                        "rollback_artifact": artifact,
                        "large_tensor_sources_repaired": bool(changed_before_restore),
                    }
                    if backup_dir is not None:
                        # Keep the byte-for-byte recovery source if the object
                        # graph restore itself failed; deleting it would turn a
                        # recoverable diagnostic failure into silent data loss.
                        self._evaluation_rollback_artifact = str(backup_path)
                        backup_dir._finalizer.detach()
                        rollback_artifact_preserved = True
                    artifact_note = (f" Recovery backup retained at {artifact}."
                                     if artifact else "")
                    raise RuntimeError(
                        "evaluation rollback could not restore the full runtime object graph."
                        + artifact_note) from exc
                if changed_before_restore:
                    details = []
                    for tid, tensor, expected, observed in changed_before_restore[:8]:
                        details.append(
                            f"{version_paths.get(tid, '<path unavailable>')} "
                            f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                            f"version={expected}->{observed}"
                            + (" content_sha_mismatch" if expected == observed else ""))
                    more = len(changed_before_restore) - len(details)
                    suffix = f"; and {more} more" if more > 0 else ""
                    raise RuntimeError(
                        "read-only evaluation mutated aliased large tensor(s); "
                        "disk-backed rollback restored them before aborting: "
                        + "; ".join(details) + suffix)
            finally:
                if backup_dir is not None and rollback_completed:
                    if external_backup_cache is None:
                        backup_dir.cleanup()
                elif backup_dir is not None and not rollback_artifact_preserved:
                    # Preserve a backup if rollback raised before completion.
                    self._evaluation_rollback_artifact = str(backup_path)
                    backup_dir._finalizer.detach()
                if versions and external_backup_cache is not None:
                    external_backup_cache.release(rollback_completed)

    def _record_dialogue_turn(self, *args, **kwargs) -> None:
        if self.dialogue_writes_enabled and not self._evaluation_depth:
            self.dialogue_state.record_turn_and_poles(*args, **kwargs)

    def _ensure_local_python_rng(self):
        rng = getattr(self, "_python_rng", None)
        if not isinstance(rng, random.Random):
            rng = random.Random(int(getattr(self, "seed", 42)) + 1907)
            self._python_rng = rng
        return rng

    def _rebuild_language_memory_record_index(self) -> None:
        """Index observed training provenance without changing its evidence."""
        index: Dict[str, int] = {}
        for row_idx, record in enumerate(getattr(self, "language_memory_records", ())):
            if not isinstance(record, dict):
                continue
            pair_id = record.get("pair_id")
            if isinstance(pair_id, str) and pair_id:
                index.setdefault(pair_id, row_idx)
        self._language_memory_record_index = index
        self._language_memory_indexed_count = len(
            getattr(self, "language_memory_records", ()))

    def _record_observed_training_pair(self, record: Dict[str, object]) -> int:
        """Store one provenance row per stable pair ID, including across epochs."""
        records = self.language_memory_records
        pair_id = str(record["pair_id"])
        if (getattr(self, "_language_memory_indexed_count", -1) != len(records)
                or not isinstance(getattr(self, "_language_memory_record_index", None), dict)):
            self._rebuild_language_memory_record_index()
        row_idx = self._language_memory_record_index.get(pair_id)
        if row_idx is not None and 0 <= row_idx < len(records):
            return row_idx
        row_idx = len(records)
        records.append(dict(record))
        self._language_memory_record_index[pair_id] = row_idx
        self._language_memory_indexed_count = len(records)
        return row_idx

    def _upgrade_training_record_status(self, row_idx: int, status: str) -> None:
        """Keep the strongest achieved status when a pair is seen in later waves."""
        if not (0 <= row_idx < len(self.language_memory_records)):
            return
        rank = {"observed": 0, "partially_trained": 1, "fully_trained": 2}
        record = self.language_memory_records[row_idx]
        if not isinstance(record, dict) or status not in rank:
            return
        current = str(record.get("training_status", "observed"))
        if rank.get(current, 0) < rank[status]:
            record["training_status"] = status

    def _transmit_temporal_vector(self, vector: torch.Tensor, *, codec_receipt=None) -> torch.Tensor:
        if self.temporal_mode == "bypass":
            return vector
        if self.temporal_mode not in {"normal", "jitter", "drop", "shuffle"}:
            raise ValueError("Unknown temporal ablation mode")
        name = self.temporal_codec.ROLE_SLOT_NAMES[0]
        events, _ = self.temporal_codec.encode_roles_into_theta_spike_train({name: vector})
        if self.temporal_mode == "jitter":
            times, neurons = events.nonzero(as_tuple=True)
            noise = torch.randint(-2, 3, times.shape,
                                  generator=self.temporal_generator).to(events.device)
            events.zero_()
            events[(times + noise).clamp(0, events.shape[0] - 1), neurons] = 1
        elif self.temporal_mode == "drop":
            keep = (torch.rand(events.shape, generator=self.temporal_generator) >= 0.3)
            events *= keep.to(events.device)
        elif self.temporal_mode == "shuffle":
            order = torch.randperm(events.shape[0], generator=self.temporal_generator)
            events = events[order.to(events.device)]
        decoded, report = self.temporal_codec.decode_roles_from_theta_spike_train(events, return_report=True)
        self.last_temporal_report = {"mode": self.temporal_mode, "event_count": int(events.count_nonzero()),
                                     "availability_fraction": report["availability_fraction"], "loss_fraction": report["loss_fraction"]}
        result = F.normalize(decoded[name].to(vector), dim=0)
        if codec_receipt is not None:
            from .trainer_handoff import data_sha256
            codec_receipt.update(event_sha256=data_sha256(events), input_sha256=data_sha256(result))
        return result

    def to(self, device):
        """Move all live tensor state owned by this Flat organism to ``device``.

        Unlike ``nn.Module.to``, this organism owns plain Python module
        objects, dictionaries, and dynamic tensor buffers. The tree walker
        moves those tensors recursively and memoizes aliases so shared state
        remains shared. CPU-backed random generators stay CPU-backed because
        their call sites intentionally create CPU random tensors.
        """
        # OrganismPhysiology deliberately owns CPU float64 zonal chemistry;
        # its integration validates and advances CPU vectors. It remains the
        # CPU producer while cortical consumers are moved by the tree walk.
        # ContextualActionGate and DualHippocampus retain CPU-owned runtime
        # contracts: the action gate explicitly copies inputs to CPU, while
        # hippocampal concept/episode state uses CPU-owned banks and traces.
        # Moving only some of either owner's tensors would split computations
        # across devices. The cortical path can still receive their CPU outputs.
        skip_ids = {id(getattr(self, "chemistry", None))}
        life = getattr(self, "life", None)
        for owner_name in ("actions", "hippo"):
            owner = getattr(life, owner_name, None)
            if owner is not None:
                skip_ids.add(id(owner))
        _move_runtime_tree(self, torch.device(device),
                           skip_ids=skip_ids)
        # InteroceptiveField creates this projection lazily on its first PFC
        # observation. If that first observation happens after Flat.to(cuda),
        # its default CPU factory would leave a CPU weight beside CUDA errors
        # and PFC spikes. Materialize the exact existing seeded initialization
        # on the destination device before the first tick; the matrix values,
        # shape and learning equation remain unchanged.
        target_device = torch.device(device)
        intero = getattr(life, "intero", None)
        if (target_device.type != "cpu" and intero is not None
                and getattr(intero, "w_pfc_to_insula", None) is None):
            pfc_width = int(life.ho.n_in)
            generator = torch.Generator().manual_seed(17)
            projection = torch.randn(
                int(intero.total_dim), pfc_width, generator=generator
            ) * (0.15 / max(1.0, pfc_width ** 0.5))
            intero.w_pfc_to_insula = projection.to(device=target_device)
        # CA3 SDR imprints and episode token traces are CPU-owned metadata:
        # SDR vectors come from `ReadoutMath.compute_cortical_sdr2048`, and
        # episode-trace pads/IDs are created as CPU integer tensors. Keep those
        # fields with their producers; continuous attractor vectors and the
        # rest of the dendritic readout still follow `target_device`.
        readout = getattr(self, "dendritic_plateau_readout", None)
        if readout is not None:
            for name in ("sdr_column_usage", "w_ca3_sdr",
                         "w_episode_trace", "w_episode_trace_len"):
                value = getattr(readout, name, None)
                if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                    setattr(readout, name, value.to(device="cpu"))
        return self

    def set_collect_telemetry(self, enabled: bool) -> None:
        """Set the runtime telemetry switch consistently across the live path."""
        value = bool(enabled)
        self.collect_telemetry = value
        moe = getattr(self, "moe_cortex", None)
        if moe is not None:
            moe.collect_telemetry = value
            mesh = getattr(moe, "synaptic_mesh", None)
            if mesh is not None:
                mesh.collect_telemetry = value
            for column in getattr(moe, "columns", ()):
                column.collect_telemetry = value
                for synapse_name in ("w_ff", "w_fb", "w_rec"):
                    synapse = getattr(column, synapse_name, None)
                    if synapse is not None:
                        synapse.collect_telemetry = value
        loop = getattr(self, "spiking_language_loop", None)
        if loop is not None:
            loop.collect_telemetry = value
        life = getattr(self, "life", None)
        if life is not None:
            life.collect_telemetry = value

    def decode_token(self, tid: int) -> str:
        token_id = int(tid)
        cache = getattr(self, "_decoded_token_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._decoded_token_cache = cache
        cached = cache.get(token_id)
        if cached is not None:
            return cached
        decoded = self.decode_tokens([token_id])
        if (token_id in self._id_to_token_raw
                and len(cache) < len(self._id_to_token_raw)):
            cache[token_id] = decoded
        return decoded

    def decode_tokens(self, ids: List[int]) -> str:
        """Decode UTF-8 only after joining bytes, including split multibyte tokens."""
        raw = "".join(self._id_to_token_raw.get(int(tid), "") for tid in ids)
        token_bytes = bytearray()
        for char in raw:
            if char in _gpt2_mod._GPT2_BYTE_DECODER:
                token_bytes.append(_gpt2_mod._GPT2_BYTE_DECODER[char])
            else:
                # Literal ASCII whitespace in small raw-token test vocabularies.
                token_bytes.extend(char.encode("utf-8"))
        return token_bytes.decode("utf-8", errors="replace")

    def encode_text(self, text: str) -> List[int]:
        text = text.strip()
        if not text:
            return []
        vocab, merges, cache = _worker_bpe_state()
        ids: List[int] = []
        for p in _GPT2_PAT.findall(" " + text):
            ids.extend(
                _bpe_encode_piece(
                    p,
                    vocab,
                    merges,
                    cache,
                )
            )
        return ids

    def get_vec64(self, tid: int) -> torch.Tensor:
        t = _exact_nonnegative_id(tid)
        if t in self._vec64_cache:
            # A returned sensory receipt is caller-owned, not a mutable
            # address into the encoder's persistent shared input cache.
            return self._vec64_cache[t].clone()
        v = self.vsa_encoder.project_token_to_cortex(t)
        if len(self._vec64_cache) < 50257:
            self._vec64_cache[t] = v
            return v.clone()
        return v

    def compute_stimulus_vec64(self, token_ids: List[int]) -> torch.Tensor:
        """Интегрирует входные токены реплики собеседника с ацетилхолиновым (ACh) фокусом на содержательных словах."""
        # Validate the entire sensory address list before the first cache
        # fill, decoder observation or temporal encoding operation.
        token_ids = [_exact_nonnegative_id(tid) for tid in token_ids]
        if not token_ids:
            return self.get_vec64(262)
        stop_words = {
            "the", "a", "an", "to", "of", "in", "on", "is", "are", "was", "were",
            "and", "or", "for", "with", "that", "this", "it", "do", "can", "you",
            "what", "how", "why", "where", "when", "who", "tell", "me", "about",
        }
        p_strip = " .,!?;:'()[]{}" + chr(34)
        weighted_sum = None
        total_w = 0.0

        for pos, tid in enumerate(token_ids):
            v = self.get_vec64(tid)
            if weighted_sum is None:
                weighted_sum = torch.zeros_like(v)
            w_str = self.decode_token(tid).strip(p_strip).lower()
            # Редкие и именные слова получают высокий холинергический вес ACh (3.5x), служебные — низкий (0.25x)
            if len(w_str) >= 4 and w_str not in stop_words:
                ach_w = 3.5 * (1.0 + 0.15 * (pos / float(max(1, len(token_ids)))))
            else:
                ach_w = 0.25
            weighted_sum = weighted_sum + ach_w * v
            total_w += ach_w

        analog = F.normalize(weighted_sum / max(1e-5, total_w), p=2, dim=-1)
        return self._transmit_temporal_vector(analog)

    def enable_integrated_organism(self, config=None, physiology_config=None):
        from ziwago.organism.integrated import IntegratedOrganism
        previous_life = getattr(self, "life", None)
        chemistry_tick = int(self.chemistry.tick)
        cortex_tick = int(self.moe_cortex.global_clock_tick)
        if chemistry_tick != cortex_tick:
            raise RuntimeError(
                "Cannot enable or reconfigure the integrated organism while "
                f"chemistry tick {chemistry_tick} and cortical tick {cortex_tick} "
                "differ; reconcile the shared event clock explicitly first.")
        # An equivalent explicit configuration is idempotent: replacing the
        # driver would discard episodic, interoceptive and local runtime state.
        if previous_life is not None and config is None:
            return
        if (previous_life is not None and config is not None
                and type(config) is type(previous_life.cfg)
                and config == previous_life.cfg
                and previous_life.n_zones == self.moe_cortex.n_columns
                and previous_life.n_input == self.moe_cortex.n_in
                and previous_life.n_neurons == self.moe_cortex.neurons_per_column):
            return
        # B.3: химия — единый владелец OrganismPhysiology, созданный при рождении.
        # Режим integrated конфигурирует контур (life/часы/обучение), но НЕ заменяет
        # объект химии: восстановленное из чекпоинта состояние сохраняется.
        # physiology_config принят для совместимости API; химия уже сконфигурирована
        # при рождении (см. __init__), поэтому здесь не пересоздаётся.
        # The cortical tick is an event counter, not a physical timestamp.
        # Preserve chemistry.time_ms and require the shared tick counter to
        # have been aligned before entering/rebuilding this runtime.
        self.life = IntegratedOrganism(self.moe_cortex.n_columns, self.moe_cortex.n_in,
                                       self.moe_cortex.neurons_per_column, self.seed, config,
                                       collect_telemetry=bool(
                                           getattr(self, "collect_telemetry", False)))
        # A caller may have moved the organism before explicitly enabling or
        # rebuilding its integrated driver. Keep the new owner on the cortex
        # device in that case.
        _move_runtime_tree(self.life, self.moe_cortex.w_router.device)
        self.moe_cortex.integrated_clock_enabled = True
        runtime_reset = previous_life is not None
        self.life.migration = {
            "chemistry_reinitialized": False,
            "from_core_clock": self.chemistry.tick,
            "cortical_knowledge_weights_preserved": True,
            "core_chemistry_preserved": True,
            "organism_runtime_state_reset": runtime_reset,
            "reset_state_components": ([
                "episodic_memory", "interoceptive_learning", "limbic_state",
                "action_state", "thalamic_state", "local_feedback_and_replay",
            ] if runtime_reset else []),
            "single_owner_from_birth": True,
        }
        self.use_ngrams = False
        self.neuromodulation_enabled = True

    def _cortical_step(self, x, concepts: Optional[List[str]] = None, *,
                       hippocampal_learning_override: Optional[bool] = None):
        # ЕДИНЫЙ КОНТУР: шаг коры всегда идёт через биологический драйвер
        # (`life` = IntegratedOrganism: таламус → TRN → AST/GW → мета-голова →
        # критичность → реле → колонки). «Голый» путь v19
        # (`moe_cortex.step(learn=False)`) удалён: он не учил кору и не имел
        # таламуса, TRN и глобального рабочего пространства.
        life = self._require_life()
        return life.present(
            self, x, concepts=concepts,
            hippocampal_learning_override=hippocampal_learning_override)

    def _require_life(self):
        """Return the single clock-owning organism driver or fail at the boundary."""
        life = getattr(self, "life", None)
        if life is None:
            raise RuntimeError("The organism contour is missing its biological driver "
                               "(life). This is an invariant violation, not a mode switch.")
        return life

    def _single_tick_cortical_step(self, x, concepts: Optional[List[str]] = None, *,
                                   hippocampal_learning_override: Optional[bool] = None):
        # Бюджет — один такт, вычислительный маршрут — полный организм.
        life = self._require_life()
        return life.present_fast(
            self, x, concepts=concepts,
            hippocampal_learning_override=hippocampal_learning_override)

    def _son_firing_rates_from_output(self, cortical_out) -> torch.Tensor:
        """Build SON input from this tick's output, never the diagnostic cache."""
        spikes = getattr(cortical_out, "zone_spikes", None)
        if not isinstance(spikes, torch.Tensor):
            raise RuntimeError("current cortical output is missing per-zone spikes")
        if spikes.ndim < 2 or spikes.shape[0] != self.moe_cortex.n_columns:
            raise ValueError("per-zone spikes do not match the cortical column count")
        return spikes.detach().float().reshape(self.moe_cortex.n_columns, -1).mean(dim=1)

    def _son_prediction_errors_from_output(self, cortical_out) -> torch.Tensor:
        """Return this tick's neuron prediction residuals for SON.

        Dendritic FEP diagnostics are training-only. They can be unavailable
        during inference and must never be reused as a current error signal.
        """
        errors = getattr(cortical_out, "zone_prediction_error", None)
        if not isinstance(errors, torch.Tensor):
            raise RuntimeError("current cortical output is missing per-zone prediction errors")
        if errors.ndim != 1 or errors.shape[0] != self.moe_cortex.n_columns:
            raise ValueError("per-zone prediction errors do not match the cortical column count")
        return errors.detach().float()

    def _language_concept_labels(self, token_ids: List[int]) -> List[str]:
        """Stable lexical labels for episodic indexing, with function words removed."""
        p_strip = " .,!?;:'()[]{}" + chr(34)
        labels = []
        seen = set()
        for tid in token_ids:
            label = self.decode_token(int(tid)).strip(p_strip).lower()
            if len(label) < 3 or label in self.CONTENT_STOP or label in seen:
                continue
            seen.add(label)
            labels.append(label)
            if len(labels) == 32:
                break
        return labels

    def step(self, sensory_input=None, dt_ms=1.0, *, scco_shadow=None):
        life = self._require_life()
        if (not math.isfinite(dt_ms) or dt_ms <= 0 or int(dt_ms) != dt_ms
                or dt_ms > life.cfg.max_step_ticks):
            raise ValueError("dt_ms must be an integer number of 1 ms neural steps within the tick budget")
        if scco_shadow is not None:
            from ..scco import ShadowSession
            if type(scco_shadow) is not ShadowSession:
                raise TypeError("scco_shadow must be a ShadowSession")
            scco_shadow.check_owner(self)
        x = (torch.zeros(self.moe_cortex.n_in, device=self.moe_cortex.w_router.device,
                         dtype=self.moe_cortex.w_router.dtype)
             if sensory_input is None else sensory_input)
        for _ in range(int(dt_ms)):
            if scco_shadow is None:
                life.tick(self, x)
            else:
                out = life.tick(self, x)
                scco_shadow.observe_committed_tick(self, out)
        return life.telemetry(self)

    def _prepare_language_sequence(self, q_vec: torch.Tensor, clause_poles=None, *,
                                   fast: bool = False,
                                   concepts: Optional[List[str]] = None,
                                   hippocampal_learning_override: Optional[bool] = None,
                                   extra_query_presentations: int = 0,
                                   theta_control=None):
        from ..cognition.language.role_address import EXTRA_QUERY_PRESENTATIONS
        if type(extra_query_presentations) is not int or not 0 <= extra_query_presentations <= EXTRA_QUERY_PRESENTATIONS:
            raise ValueError("Invalid query presentation budget")
        poles = [q_vec] if clause_poles is None else clause_poles
        life = self._require_life()
        hippo = getattr(life, "hippo", None)
        if hippo is not None:
            hippo._language_recall = None
            hippo.episodic.reset_ca3_sequence()
        # Inference may spend one full organism tick per query pole; training
        # and evaluation use the same pathway with its configured dwell budget.
        if fast:
            step = lambda x: self._single_tick_cortical_step(
                x, concepts=concepts,
                hippocampal_learning_override=hippocampal_learning_override)
        else:
            step = lambda x: self._cortical_step(
                x, concepts=concepts,
                hippocampal_learning_override=hippocampal_learning_override)
        cortex = getattr(self, "moe_cortex", None)
        if getattr(cortex, "capture_query_integration", False):
            # Start before the first physical query tick, including motor prep.
            # Only the attribution starts afresh. Membranes keep their history.
            cortex._query_integration = {}
        try:
            first = step(q_vec)
            self.last_cortical_trajectory_trace = [list(first.active_expert_names)]
            for pole in poles[1:]:
                out = step(pole)
                self.last_cortical_trajectory_trace.append(list(out.active_expert_names))
            motor = F.normalize(torch.roll(poles[-1], shifts=1, dims=-1), p=2, dim=-1)
            # CA3/query processing is already complete; refresh the slower episodic
            # system once for this request so the first generated token has current
            # hippocampal state even when the prompt is shorter than the interval.
            out = step(motor)
            if list(out.active_expert_names) != self.last_cortical_trajectory_trace[-1]:
                self.last_cortical_trajectory_trace.append(list(out.active_expert_names))
            # Explicit experimental sensory exposures, not a theta override.
            # Each exposure consumes the same native single-tick path as
            # training/free query preparation, and carries no answer token.
            # Adaptive termination uses only the actual retained/native DHT
            # receipt, owner/address validation and the immediate next-token
            # consistency check. It never observes the supervised target.
            decoder_query = self._decoder_query(q_vec, poles) if theta_control is not None else None
            for _ in range(extra_query_presentations):
                if theta_control is not None and theta_control.stop_after(
                        getattr(life, "_last_hippo", None), decoder_query):
                    break
                out = self._single_tick_cortical_step(
                    q_vec, concepts=concepts,
                    hippocampal_learning_override=hippocampal_learning_override)
                if theta_control is not None:
                    theta_control.completed_extra += 1
                if list(out.active_expert_names) != self.last_cortical_trajectory_trace[-1]:
                    self.last_cortical_trajectory_trace.append(list(out.active_expert_names))
            # The last allowed presentation can also be the first valid hit.
            if theta_control is not None and theta_control.stop_status == "budget_exhausted":
                theta_control.stop_after(getattr(life, "_last_hippo", None), decoder_query)
            return first
        except BaseException:
            if getattr(cortex, "capture_query_integration", False):
                cortex._query_integration = None
            raise

    @staticmethod
    def _decoder_query(q_vec, poles):
        """One clause aggregation for training, teacher forcing and free decoding."""
        if len(poles) <= 1:
            return q_vec
        unit = [F.normalize(pole.to(q_vec), p=2, dim=0) for pole in poles]
        return F.normalize(torch.stack(unit).sum(dim=0), p=2, dim=0)

    def _prepare_language_query(
        self, prompt: str, q_raw: torch.Tensor, *, use_ngrams: bool = False,
        enable_multi_hop: bool = False, role_filler_bindings: Optional[Dict[str, str]] = None,
        fast: bool = False,
        hippocampal_learning_override: Optional[bool] = None,
        query_preparation_mode: str = "native",
    ):
        if query_preparation_mode not in self.QUERY_PREPARATION_MODES:
            raise ValueError(
                f"query_preparation_mode must be one of {sorted(self.QUERY_PREPARATION_MODES)}")
        detail_pending = getattr(getattr(self, "spiking_language_loop", None), "detail_pending", None)
        if detail_pending is not None:
            detail_pending.zero_()
        from ..cognition.language.role_address import (
            split_scene_request, bind_request, MAX_REQUEST_TOKENS, EXTRA_QUERY_PRESENTATIONS)
        from .recall_probe import current_probe
        probe = current_probe(self)
        capture_address = probe is not None and probe.capture_role_addressing
        requested_mode = query_preparation_mode
        adaptive = requested_mode in ("role_address_adaptive", "role_address_adaptive_retry")
        retry = requested_mode in ("role_address_theta_retry", "role_address_adaptive_retry")
        role_address = requested_mode in ("role_address", "role_address_theta") or adaptive or retry
        extra = EXTRA_QUERY_PRESENTATIONS if (
            requested_mode in ("native_theta", "role_address_theta") or adaptive or retry) else 0
        from .token_balance import current_training_scope
        training_scope = current_training_scope(self)
        capture_training_query = training_scope is not None and training_scope.episodic_contrast is not None
        theta_control = None
        if adaptive or retry or (capture_training_query and extra):
            from ..memory.adaptive_theta import ThetaPreparation
            theta_control = ThetaPreparation(getattr(self._require_life(), "hippo", None),
                                               adaptive=adaptive, retry=retry)
        # The new experimental modes do not touch the retired N-gram path.
        if use_ngrams and (role_address or extra):
            raise ValueError("Wave51 query modes require native decoding")
        if role_address or extra:
            query_preparation_mode = "native"
        role_status = "native"
        addressed = query_preparation_mode == "addressed"
        if addressed:
            query_preparation_mode = "consistent"
            self.last_cue_support = None
        paired = query_preparation_mode == "paired"
        if paired:
            from ..cognition.language.role_alignment import paired_query
            source_ids = self.encode_text(prompt)
            aligned = paired_query(source_ids, getattr(self, "voice_phase_map", None))
            if aligned != source_ids:
                # Only the sensory view changes. Keep the original dialogue,
                # the user's bindings and every token of the request suffix.
                prompt = self.decode_tokens(aligned)
                if self.encode_text(prompt) != aligned:
                    raise ValueError("Paired sensory transport is not BPE-reversible")
            query_preparation_mode = "phase"
        poles = ([q_raw] if use_ngrams else self.compute_clause_attractor_poles(
            prompt, enable_multi_hop=enable_multi_hop, role_filler_bindings=role_filler_bindings))
        contrast = getattr(self, "ca3_contrast_memory", None)
        if contrast is not None:
            self.last_cue_support = None
            if (not use_ngrams and query_preparation_mode == "native" and len(poles) == 1
                    and len(self.last_selected_ca3_pole_indices) == 1):
                # The raw retrieval telemetry still names the original attractor.
                # Both the preparatory ticks and SLL receive the same transformed cue.
                transmitted, self.last_cue_support = contrast.transmit(
                    self.last_selected_ca3_pole_indices[0], prompt, poles[0])
                poles = [transmitted]
        q_vec = poles[0]
        native_address = q_vec.detach().clone() if capture_address else None
        if role_address:
            parts = split_scene_request(prompt)
            role_status = "native_fallback"
            # Explicit multi-hop remains a native multi-pole operation.
            if parts is not None and not enable_multi_hop:
                scene, request = parts
                request_ids = self.encode_text(request)
                if 0 < len(request_ids) <= MAX_REQUEST_TOKENS:
                    scene_vec = self.compute_stimulus_vec64(self.encode_text(scene))
                    code = q_raw.new_tensor(bind_request([
                        self.get_vec64(t).detach().cpu().tolist() for t in request_ids]))
                    request_vec = self._transmit_temporal_vector(code)
                    # Preserve a continuous scene component while the ordered
                    # request key bypasses nearest-pole collapse. This is an
                    # input representation only: the native CA3/readout still
                    # owns learning, trace conflicts and recall validation.
                    if float(request_vec.norm()) > 0. and float(scene_vec.norm()) > 0.:
                        chosen = F.normalize(.35 * scene_vec.to(q_raw) + .65 * request_vec, dim=0)
                        if float(chosen.norm()) > 0.:
                            q_vec, poles = chosen, [chosen]
                            role_status = "bound_request"
        if query_preparation_mode == "native" or len(poles) != 1:
            # Preserve the original call order and pole routing by default, and
            # retain the native multi-pole route for clause/multi-hop requests.
            prompt_concepts = self._language_concept_labels(self.encode_text(prompt))
            options = {"fast": fast, "concepts": prompt_concepts,
                       "hippocampal_learning_override": hippocampal_learning_override}
            if extra:
                options["extra_query_presentations"] = extra
            if theta_control is None:
                first = self._prepare_language_sequence(q_vec, poles, **options)
            else:
                from ..memory.adaptive_theta import theta_preparation
                with theta_preparation(theta_control):
                    first = self._prepare_language_sequence(
                        q_vec, poles, theta_control=theta_control, **options)
        else:
            # Compute the V6 ordered-residual input from prompt-only BPE
            # vectors and the already selected native pole. The legacy arm
            # preserves the former timing (native prep, then transmission);
            # consistent/angle-control transmit before prep and use the same
            # chosen query for both existing prep ticks and the answer route.
            from ..cognition.language.query_preparation import (
                finish_ordered_residual, prepare_one_pole,
                prepare_ordered_residual_input,
            )
            native = q_vec
            prompt_ids = self.encode_text(prompt)
            prompt_concepts = self._language_concept_labels(prompt_ids)
            phase = None
            if query_preparation_mode == "phase":
                phase = getattr(self, "voice_phase_map", None)
                if phase is None:
                    raise ValueError("Phase preparation requires a calibrated voice profile")
                if paired and "question_order" not in phase:
                    # The whole query was transported once above. Never apply
                    # a second, more permissive transformation to its residual.
                    phase = {k:phase[k] for k in ("center","rms")}
                query_preparation_mode = "consistent"
            ordered_input, query_report = prepare_ordered_residual_input(
                self, prompt, native, token_ids=prompt_ids, phase=phase,event_aligned=paired)
            if detail_pending is not None and phase is not None:
                detail_pending.copy_(query_report["detail_input"])
            sequence_options = {
                "fast": fast,
                "concepts": prompt_concepts,
                "hippocampal_learning_override": hippocampal_learning_override,
            }
            if query_preparation_mode == "legacy":
                first = self._prepare_language_sequence(
                    native, poles, **sequence_options)
                chosen, _query_report = finish_ordered_residual(
                    self, native, ordered_input, query_report)
            else:
                chosen, _query_report = finish_ordered_residual(
                    self, native, ordered_input, query_report)
                if addressed:
                    from ..cognition.language.event_address import reinstate
                    chosen, self.last_cue_support = reinstate(
                        self.life.hippo.episodic.episodes, prompt, chosen,
                        _query_report["lexical_transmitted"])
                prepared = {}

                def prepare_selected_sequence(prep, prep_poles, **options):
                    prepared["first"] = self._prepare_language_sequence(
                        prep, prep_poles, **options)
                    return prepared["first"]

                prepare_one_pole(
                    native, chosen, query_preparation_mode,
                    roll=lambda vector, offset: vector.roll(offset, 0),
                    prepare_sequence=prepare_selected_sequence,
                    **sequence_options,
                )
                first = prepared["first"]
            q_vec = chosen
        theta_report = (theta_control.report() if theta_control is not None else
                        {"adaptive": False, "retry": False, "deferred_associative": 0,
                         "completed_extra": extra, "stop_status": "fixed_budget",
                         "last_recall_status": None, "verified_episode_ids": []})
        if capture_training_query:
            training_scope.query_rows.append({"mode": requested_mode, "status": role_status,
                                              "theta_control": theta_report})
        if capture_address:
            from .trainer_handoff import data_sha256
            chosen = self._decoder_query(q_vec, poles)
            probe.query_rows.append({
                "mode": requested_mode, "status": role_status,
                "native_sha256": data_sha256(native_address),
                "chosen_sha256": data_sha256(chosen),
                "chosen_vector": chosen.detach().cpu().float().tolist(),
                "extra_query_presentations": extra,
                "theta_control": theta_report,
                "end_tick": probe.executed_ticks,
            })
        return q_vec, poles, first

    # ── Диагностика конфликта «префикс ↔ эпизод» ──
    # Legacy-порог может отмечать устойчивый конфликт, но не останавливает
    # генерацию и не отключает наблюдение кредитного сигнала.
    # Биологическая опора: Dudai & Marlat (1997) memory gating и Kumford et al.
    # (2007) hippocampal–neocortical gating — при расхождении входа и извлечённой
    # памяти приоритет решает ацетилхолин: высокий АЦх — режим кодирования
    # (вход принимается, порог терпимости выше), низкий — режим извлечения
    # (расхождение означает, что продолжать нечего).
    language_conflict_arbitration = False
    language_conflict_abstain_steps = 3
    # Порог и прирост порога от АЦх выбраны по ИЗМЕРЕННОМУ разделению
    # (v19_compose_conflict_diag3_20261109.json, 16 условий):
    #   на траектории (дословный префикс / перефраз вопроса) максимальная
    #   длина серии шагов выше порога = 1 при пороге 0.035 → арбитраж не срабатывает;
    #   вне траектории (перефраз ответа) = 13 → срабатывает всегда.
    # Диапазон 0.035…0.065 (нижняя граница зазора + вклад АЦх) даёт полное
    # разделение при любом состоянии.
    language_conflict_threshold_base = 0.035
    language_conflict_ach_gain = 0.03
    language_conflict_ach_full = 1.2

    # ── Сквозная нейромодуляция языкового контура ────────────────────────────
    # Модуляция в проекте уже реализована: chemistry.s (ACh/NE/DA/5-HT/окситоцин/
    # кортизол/аденозин), f_mod — трёхфакторный химический гейт, phi_cort — окно
    # пластичности. Но языковой контур её обходил: выбор токена не зависел от
    # состояния организма. Здесь химия включается в решение токена.
    # Сквозная нейромодуляция включена по умолчанию. Гейты НОРМИРОВАНЫ относительно опорного
    # состояния модели (`neuromodulatory_gains`): в опорной точке все гейи равны
    # 1.0, поэтому поведение обученной модели совпадает с выключенной
    # модуляцией, а ЛЮБОЕ отклонение состояния (стресс, сон, новизна, награда)
    # меняет генерацию. Это и есть «разные состояния → разная речь».
    neuromodulation_enabled = True
    chemistry_actuation_enabled = True

    # ── Апикальная гиппокампальная обратная связь в языковой контур ────────────
    # Связывает память и речь: аттрактор CA3, извлечённый по вопросу, возвращает
    # в кору содержание эпизода (через SDR-привязку полюса), и кора может
    # воспроизвести ответ даже когда локальный префикс ушёл с траектории.
    # В v20 CA3 cue является штатным источником контекста mesh. Слабое сходство
    # всё ещё отсекается apical_min_resonance; gate не подменяет retrieval.
    apical_feedback_enabled = True

    # Ёмкость позиционного кода ответа: сколько шагов позиции ридеаут вообще
    # различает. Исторически 64 — из этого следовал ВНЕШНИЙ обрез ответов до 63
    # токенов (куррикула, гейт допуска, max_response_tokens). Окно расширяемое:
    # при загрузке чекпоинта с меньшим окном позиции достраиваются, а не
    # урезаются. Нерасширенные позиции ещё не обучены — за них отвечает
    # тренировка, а не конструкция.
    # Переопределяется переменной окружения ZIWAGO_POSITION_WINDOW (например, 256),
    # чтобы окно менялось без правки кода; фактическое значение пишется в отчёты.
    language_position_window = int(os.environ.get("ZIWAGO_POSITION_WINDOW", "64") or 64)
    TRAINABLE_LANGUAGE_MODULES = frozenset({
        "dendritic", "spiking", "ba44", "onset", "hippocampus",
    })

    def _normalize_training_modules(self, modules) -> set[str]:
        """Resolve a reproducible module-only training scope.

        The current language core trains mesh, syntax and memory mechanisms.
        Additive PC and chemistry-path policies belong to the retired decoder.
        """
        if modules is None:
            return set(self.TRAINABLE_LANGUAGE_MODULES)
        if isinstance(modules, str):
            values = [part.strip().lower() for part in modules.split(",") if part.strip()]
        else:
            values = [str(part).strip().lower() for part in modules if str(part).strip()]
        if not values or "joint" in values:
            return set(self.TRAINABLE_LANGUAGE_MODULES)
        selected = set(values)
        unknown = selected - self.TRAINABLE_LANGUAGE_MODULES
        if unknown:
            raise ValueError(f"Unknown training module(s): {sorted(unknown)}")
        return selected

    def measure_living_state(self) -> Dict[str, float]:
        """Живое состояние организма — источник входов нейрохимии.

        Нейрохимия не должна получать константы «по расписанию»: тогда она
        декорация, а не часть организма. Здесь каждый вход ИЗМЕРЕН:
          * activity — плотность спайков последнего растра (реальная активность);
          * spikes  — суммарное число спайков (расход энергии);
          * novelty — ошибка предсказания (сюрприз; NE реагирует на новизну);
          * attention — концентрация маршрутизации (ACh = внимание);
          * drive   — фактическая потребность в бодрствовании (орексин);
          * stress  — рассогласование ожидания и результата (кортизол).
        """
        loop = getattr(self, "spiking_language_loop", None)
        activity = 0.0
        spikes = 0.0
        novelty = 0.0
        attention = 0.0
        stress = 0.0
        if loop is not None:
            raster = getattr(loop, "last_spike_raster", None)
            if raster is not None and raster.numel():
                values = raster.float()
                spikes = float(values.sum())
                # Активность — доля вовлечённых колонок, а не счётчик спайков:
                # величина должна быть нормирована, иначе она насыщается.
                activity = min(1.0, float((values > 0).float().mean()))
                # Внимание — концентрация маршрутизации: доля спайков в трёх
                # самых активных колонках (размытость роутинга = низкое внимание).
                column_totals = values.sum(dim=0)
                total = float(column_totals.sum())
                if total > 0:
                    top = torch.topk(column_totals, min(3, column_totals.numel())).values
                    attention = min(1.0, float(top.sum()) / total)
            apical = getattr(loop, "last_apical_error", None)
            if apical is not None and apical.numel():
                novelty = min(1.0, float(apical.float().abs().mean()) / 1.5)
            loss = float(getattr(loop, "last_loss", 0.0) or 0.0)
            stress = min(1.0, max(0.0, loss - math.log(max(2, len(loop.token_to_col) or 2))))
        # Потребность в бодрствовании: чем выше активность и дофамин, тем
        # сильнее удерживается wake-аттрактор (орексин). Аденозин, в свою
        # очередь, ПОДАВЛЯЕТ орексинергические нейроны — поэтому давление сна
        # снижает потребность в бодрствовании, и wake-аттрактор может рухнуть
        # (Borbely two-process: именно так засыпание и наступает).
        drive = min(1.0, max(0.0, (0.6 * activity + 0.4 * float(self.chemistry.s.da))
                             * (1.0 - 0.9 * float(self.chemistry.s.ado))))
        return {"activity": activity, "spikes": min(1.0, spikes / 64.0), "novelty": novelty,
                "attention": attention, "drive": drive, "stress": stress}

    def modulator_bundle(self) -> Dict[str, float]:
        """Единый пакет модуляторов: химия и нейрон читают ОДНО и то же состояние.

        Это то, что превращает набор разрозненных слоёв в единый организм:
        пластичность, генерация и выбор действия читают один и тот же
        модуляторный вектор, а не каждый — свой скаляр.
        """
        if hasattr(self, "life"):
            return self.life.modulator_bundle(self)
        s = self.chemistry.s
        return {
            "ach": float(s.ach), "ne": float(s.ne), "da": float(s.da),
            # Фазовая DA — знаковый импульс, а не тоническая. В v20 синапс
            # переводится в режим `externally_clocked`, где гейт DA берётся
            # ИМЕННО из знаковой фазы (0 — нет импульса, ± — предупреждающее
            # значение). Тоническая DA в этот слот означала бы, что фазовая
            # модуляция никогда не работает.
            "da_phasic": float(s.da),  # v19 (life is None): фазовых импульсов нет — тонический fallback, как в NeuroChemistry
            "ht": float(s.ht), "cort": float(s.cort),
            "ecb": float(s.ecb), "ado": float(s.ado), "ox": float(s.ox),
            "lactate": float(s.lactate), "no": float(s.no),
            "f_mod": float(self.chemistry.f_mod(energy_ok=1.0)),
            "p_release": float(self.chemistry.p_release()),
            "awake": bool(self.chemistry.is_awake),
        }

    def _raw_neuromod_gains(self) -> Dict[str, float]:
        """Абсолютные усиления контуров из текущего состояния химии.

        Биологические соответствия (уже принятые в проекте):
          ACh  ↑ — холинергическая активация коры и усиление NMDA-пластичности;
                  высокий ACh = режим кодирования, вход неокортекса доминирует;
          NE   ↑ — гейн-контроль и повышение сигнал/шум (в коре NE уже гасит
                  шум: ne_snr_damp в core/neuron.py);
          DA   ↑ — дофаминергическая gates пластичности и сигнал вознаграждения;
          5-HT ↑ — терпение/ожидание, снижает импульсивность выбора.
        """
        # These are actual transmitted chemical observations. The owner has
        # scalar [0,2] concentration states; NaN/Inf or a malformed restored
        # axis is not equivalent to a nominal or saturated receptor signal.
        try:
            s = self.chemistry.s
        except AttributeError as exc:
            raise ValueError("neuromodulatory chemistry state is missing") from exc
        levels = {}
        for channel in ("ach", "ne", "da", "ht"):
            try:
                raw_level = getattr(s, channel)
            except AttributeError as exc:
                raise ValueError(f"neuromodulatory chemistry {channel} is missing") from exc
            value = _finite_real("neuromodulatory chemistry " + channel, raw_level)
            if not 0.0 <= value <= 2.0:
                raise ValueError(f"neuromodulatory chemistry {channel} must be in [0, 2]")
            levels[channel] = value
        ach, ne, da, ht = (levels[channel] for channel in ("ach", "ne", "da", "ht"))
        # нормировка к номинальным значениям ChemState (da .5 / ne .3 / ach .5 / ht .3)
        ach_n = ach / 0.5
        ne_n = ne / 0.3
        da_n = da / 0.5
        ht_n = ht / 0.3
        return {
            # корковый (спайковый) канал: усиливается холинергически и норадреналином
            "cortical_gain": float(max(0.5, min(2.0, 0.55 * ach_n + 0.45 * ne_n))),
            # гиппокампальный (дендритный) канал: усиливается при низком ACh
            # (режим извлечения), когда вход неокортекса отодвинут
            "readout_gain": float(max(0.5, min(2.0, 1.0 / max(0.25, 0.35 * ach_n + 0.65)))),
            # порог решения: норадреналин (новизна) поднимает, 5-HT (терпение) снижает
            "threshold_shift": float(max(-0.02, min(0.02, 0.012 * ne_n - 0.008 * ht_n))),
            # дофаминергическая/серотонинергическая управляемая эксплуатация
            # DA/5-HT alter the PC pathway relative to dendritic and spiking
            # evidence; this is not a common positive scale on all logits.
            "pc_gain": float(max(0.5, min(1.5, 0.6 * da_n + 0.4 * ht_n))),
            # NE raises the number of retrieval candidates under surprise.
            "retrieval_budget_gain": float(max(0.75, min(1.5, 1.0 + 0.25 * (ne_n - 1.0)))),
            # Higher 5-HT supports patience by lowering the EOS candidate logit.
            "eos_bias": float(max(-0.3, min(0.3, -0.15 * (ht_n - 1.0)))),
        }

    def neuromodulatory_gains(self) -> Dict[str, float]:
        """Усиления относительно ОПОРНОГО состояния (химия на момент загрузки).

        Относительность нужна для честности: поведение обученной модели при
        включённой модуляции и опорном состоянии совпадает с выключенной,
        а любые отклонения состояния (стресс, сон, новизна, награда) меняют
        поведение — это и есть «разные состояния → разная генерация».
        """
        raw = self._raw_neuromod_gains()
        ref = _validated_neuromod_reference(getattr(self, "_neuromod_reference", None))
        gains = {}
        for key, value in raw.items():
            if key in _NEUROMOD_ADDITIVE_CHANNELS:
                gains[key] = float(value - ref[key])
            else:
                gains[key] = float(value / ref[key])
        return gains

    def _language_conflict_signal(self, logits: torch.Tensor) -> float:
        """Конфликт «входящий префикс ↔ извлечённый эпизод» через уверенность.

        Дендритный канал несёт извлечённый эпизод, корковый — входящий префикс.
        Когда они расходятся, распределение по токенам становится плоским: модель
        не знает, что сказать дальше. Тот же механизм (плоская salience) раньше
        выбирал неверный полюс. 0.0 — полная уверенность, 1.0 — полная неопределённость.
        """
        if logits is None or not logits.numel():
            return 1.0
        # Only the largest candidate probability is needed. Avoid materializing
        # a full vocabulary-sized probability vector for a scalar confidence.
        log_p1 = logits.max() - torch.logsumexp(logits, dim=0)
        p1 = float(log_p1.exp())
        n = int(logits.numel())
        uniform = 1.0 / max(1, n)
        confidence = (p1 - uniform) / max(1e-9, 1.0 - uniform)
        return max(0.0, min(1.0, 1.0 - confidence))

    def _language_conflict_threshold(self) -> float:
        """Порог конфликта, модулируемый состоянием организма.

        АЦх — режим кодирования/извлечения (Dudai & Marlat): высокий АЦх — вход
        неокортекса принимается, порог терпимости выше; низкий — расхождение
        означает, что продолжать нечего, пород строже. Дополнительно порог
        сдвигается норадреналином (новизна) и 5-HT (терпение) — то есть
        модуляция здесь та же, что и на всём остальном организме.
        """
        try:
            ach = float(getattr(self.chemistry.s, "ach", 0.5))
        except Exception:
            ach = 0.5
        if not bool(getattr(self, "chemistry_actuation_enabled", True)):
            physiology = getattr(self.chemistry, "physiology_cfg", None)
            if physiology is not None:
                ach = float(physiology.ach_baseline)
        ach_norm = max(0.0, min(1.0, ach / max(1e-9, float(self.language_conflict_ach_full))))
        threshold = float(self.language_conflict_threshold_base) + float(self.language_conflict_ach_gain) * ach_norm
        if (bool(getattr(self, "neuromodulation_enabled", False))
                and bool(getattr(self, "chemistry_actuation_enabled", True))):
            threshold += float(self.neuromodulatory_gains().get("threshold_shift", 0.0))
        return threshold

    @staticmethod
    def _language_apical_cache_key(q_vec: torch.Tensor) -> Tuple[str, Tuple[int, ...], bytes]:
        """Exact content key; storing 256 bytes avoids hash-collision aliasing."""
        query = q_vec.detach().contiguous().cpu()
        return str(query.dtype), tuple(query.shape), query.numpy().tobytes()

    @staticmethod
    def _language_apical_memory_stamp(readout) -> Tuple[object, ...]:
        """Cheaply invalidate a query cache when any retrieval source mutates."""
        stamp = []
        for name in _APICAL_CACHE_DEPENDENCIES:
            value = getattr(readout, name, None)
            if not isinstance(value, torch.Tensor):
                stamp.append((name, None))
                continue
            stamp.append((name, id(value), int(value.data_ptr()), tuple(value.shape),
                          str(value.dtype), int(getattr(value, "_version", 0))))
        return tuple(stamp)

    def _language_apical_context(self, q_vec: torch.Tensor) -> Optional[Dict[str, object]]:
        """Эпизод, извлечённый по вектору запроса (для апикальной обратной связи).

        Вектор запроса не меняется в течение генерации ответа, поэтому извлечение
        выполняется один раз и кэшируется по содержимому вектора.
        """
        if not bool(getattr(self, "apical_feedback_enabled", False)):
            return None
        ro = self.dendritic_plateau_readout
        # This mutable scalar is consumed by resolve_episode_pole itself. A
        # tensor-only memory stamp cannot authenticate the decision boundary.
        threshold = _finite_real("apical_min_resonance", ro.apical_min_resonance)
        key = self._language_apical_cache_key(q_vec)
        memory_stamp = self._language_apical_memory_stamp(ro)
        cache = getattr(self, "_apical_episode_cache", None)
        try:
            admission = _APICAL_CACHE_ADMISSIONS.get(self)
        except TypeError:
            # Lightweight/non-weak-referenceable compatibility receivers
            # may use the actual lookup but cannot reuse a live proof.
            admission = None
        if (isinstance(cache, dict) and admission is not None
                and admission["cache"] is cache and admission["readout"]() is ro
                and admission["pid"] == os.getpid()
                and admission["threshold"] == threshold
                and admission["device"] == q_vec.device
                and cache.get("key") == key
                and cache.get("memory_stamp") == memory_stamp
                and _apical_receipt_signature(cache) == admission["receipt"]
                and all((ref() is getattr(ro, name, None) and ref() is not None)
                        if ref is not None else not isinstance(getattr(ro, name, None), torch.Tensor)
                        for name, ref in zip(_APICAL_CACHE_DEPENDENCIES, admission["sources"]))):
            return _copy_apical_receipt(cache)
        pole_idx, resonance = ro.resolve_episode_pole(q_vec)
        trace = ro.episode_trace(pole_idx) if pole_idx is not None else []
        if pole_idx is not None:
            trace_status = ro.episode_trace_status(pole_idx)
        elif int(ro.w_ca3_attractors.shape[0]) == 0:
            trace_status = "no_poles"
        else:
            trace_status = "below_resonance_threshold"
        entry: Dict[str, object] = {
            "key": key, "memory_stamp": memory_stamp, "pole_idx": pole_idx,
            "resonance": resonance, "trace": trace,
            "trace_status": trace_status,
        }
        self._apical_episode_cache = entry
        # The stored historical receipt remains byte-for-byte compatible;
        # restored dictionaries are fresh objects and therefore cannot be
        # accepted just because a serialized pointer stamp happens to match.
        # Weak source references also prevent allocator identity reuse from
        # authenticating a different tensor at the same address/version.
        try:
            sources = tuple(weakref.ref(value) if isinstance(value, torch.Tensor) else None
                            for value in (getattr(ro, name, None)
                                          for name in _APICAL_CACHE_DEPENDENCIES))
            _APICAL_CACHE_ADMISSIONS[self] = {
                "cache": entry, "readout": weakref.ref(ro), "pid": os.getpid(),
                "threshold": threshold, "device": q_vec.device,
                "receipt": _apical_receipt_signature(entry), "sources": sources,
            }
        except TypeError:
            pass  # The result is valid, but no process-local cache proof.
        return _copy_apical_receipt(entry)

    def _language_apical_cue(self, ctx: Dict[str, object], pos: int) -> Optional[torch.Tensor]:
        """«Куда двигаться»: элемент гиппокампальной траектории для позиции `pos`.

        pos == 0 → сам стимул (полюс CA3): переход «стимул → первый токен ответа»
                   (то же, что делает матрица `w_stimulus_to_onset`);
        pos > 0  → элемент траектории на позиции pos-1: переход «токен → следующий токен».
        """
        ro = self.dendritic_plateau_readout
        if ctx.get("trace_status", "missing") != "unique":
            return None
        trace = ctx.get("trace") or []
        if pos == 0:
            pole_idx = ctx.get("pole_idx")
            if pole_idx is None or pole_idx >= int(ro.w_ca3_attractors.shape[0]):
                return None
            return ro.w_ca3_attractors[int(pole_idx)]
        if pos - 1 >= len(trace):
            return None
        tid = int(trace[pos - 1])
        if tid < 0:
            return None
        return self.get_vec64(tid)

    @staticmethod
    def _align_mesh_scores_to_readout(mesh_scores: torch.Tensor,
                                     mesh_token_ids: List[int],
                                     readout_token_ids: List[int]) -> torch.Tensor:
        """Align temporal-decoder evidence with dendritic readout columns."""
        scores = mesh_scores.detach().flatten()
        source_ids = [int(token) for token in mesh_token_ids]
        target_ids = [int(token) for token in readout_token_ids]
        if scores.numel() != len(source_ids):
            raise ValueError("Mesh score count does not match its token ID order.")
        if source_ids == target_ids:
            return scores
        source_col = {token: index for index, token in enumerate(source_ids)}
        aligned = scores.new_zeros(len(target_ids))
        for target_col, token in enumerate(target_ids):
            source_index = source_col.get(token)
            if source_index is not None:
                aligned[target_col] = scores[source_index]
        return aligned

    def _present_language_window(self, x, *, concepts, cortical_learning,
                                 hippocampal_learning, dwell_value_signal,
                                 min_dwell, extra_windows):
        """One onset per token, bounded physical continuation, one decoder read."""
        life = self._require_life()
        full = getattr(life.cfg, "language_full_window", False)
        options = dict(concepts=concepts, plastic_override=cortical_learning,
                       hippocampal_learning_override=hippocampal_learning,
                       dwell_value_signal=dwell_value_signal,
                       dwell_min_ticks=int(life.cfg.ticks_per_token) if full else min_dwell)
        if (extra_windows and full and cortical_learning is False and
                getattr(self.spiking_language_loop, "stop_on_zonal_event", False)):
            options["stop_on_zonal_event"] = True
        if not extra_windows:
            return life.present(self, x, **options)
        windows, reports = [], []
        for attempt in range(extra_windows + 1):
            # Bounded recovery owns this budget. Do not stack refractory retries.
            with recovery_window(self, attempt, cortical_learning, last=attempt == extra_windows):
                result = life.present(self, x, **options, token_event_at_start=attempt == 0,
                                      dwell_refractory_continuation=False)
            frames = tuple(getattr(result, "zone_event_frames", ()))
            masks = [self.spiking_language_loop._final_zonal_source_mask(frame)
                     for frame in frames if getattr(frame, "mesh_activity", None) is not None]
            observed = [mask for mask in masks if isinstance(mask, torch.Tensor)]
            event = any(bool(mask.any()) for mask in observed)
            reports.append(dict(window=attempt, actual_ticks=len(frames), final_zonal_event=event))
            if full:
                windows.append(result)
            if event or not observed or str(self.chemistry.phase) != "awake":
                break
        output = copy.copy(result)
        total = sum(row["actual_ticks"] for row in reports)
        report = dict(getattr(result, "dwell_telemetry", {}) or {})
        report.update(recovery_windows=reports, recovery_extra_windows_used=len(reports) - 1,
                      recovery_total_ticks=total)
        if full and len(windows) > 1:
            output.zone_event_frames = tuple(f for w in windows for f in w.zone_event_frames)
            output.spike_count_window = torch.cat([w.spike_count_window for w in windows], dim=0)
            # Each window's expert list is the union of its observed physical
            # ticks (Integrated.present), not just its last route. Reconcile
            # that union across recovery windows as well: otherwise an earlier
            # zone can have a nonzero averaged gate and a recorded physical
            # event but disappear from the receipt, rejecting replay credit.
            # Lightweight legacy probe objects may omit the named expert list.
            if all(hasattr(w, "active_expert_ids") and hasattr(w, "active_expert_names")
                   for w in windows):
                experts = {cid: name for w in windows
                           for cid, name in zip(w.active_expert_ids, w.active_expert_names, strict=True)}
                output.active_expert_ids = sorted(experts)
                output.active_expert_names = [experts[cid] for cid in output.active_expert_ids]
            # Each physical window returned tick means. Preserve the final
            # instantaneous state and aggregate only the temporal summaries.
            for field in ("combined_spikes", "combined_l5_drive", "combined_formal_l5_drive",
                          "gating_weights"):
                if total and all(isinstance(getattr(w, field, None), torch.Tensor) for w in windows):
                    setattr(output, field, sum(getattr(w, field) * len(w.zone_event_frames)
                                               for w in windows) / total)
            report["actual_ticks"] = total
        output.dwell_telemetry = report
        return output

    def _language_token_components(self, q_vec: torch.Tensor, prefix: List[int], pos: int,
                                   candidate_cols: Optional[List[int]] = None,
                                   syntax_context: Optional[torch.Tensor] = None,
                                   syntax_state: Optional[Dict[str, object]] = None,
                                   cortical_learning: Optional[bool] = None,
                                   hippocampal_learning: Optional[bool] = None,
                                   ablation: Optional[Dict[str, bool]] = None,
                                   episodic_votes: Optional[Dict[int, float]] = None,
                                   tdr_context_scores: Optional[Dict[int, float]] = None,
                                   use_tdr_context: bool = True,
                                   include_auxiliary_heads: bool = True,
                                   output_token_ids: Optional[List[int]] = None,
                                   mesh_recovery_extra_windows: int = 0,
                                   source_gains: Optional[Dict[str, float]] = None,
                                   residual_training=None):
        """Run one zone/mesh step with separate context and output vocabularies.

        ``candidate_cols`` bounds only dendritic readout context work;
        ``output_token_ids`` names the temporal mesh decoder's full output.
        """
        read_only_scoring = not include_auxiliary_heads or cortical_learning is False
        if residual_training is not None:
            from .residual_learning import ResidualLearningSession
            if not isinstance(residual_training, ResidualLearningSession):
                raise TypeError("Expected native residual learning session")
            residual_training.begin(self, prefix, pos, cortical_learning=cortical_learning,
                hippocampal_learning=hippocampal_learning, include_auxiliary_heads=include_auxiliary_heads,
                ablation=ablation, source_gains=source_gains)
        if source_gains is not None:
            if include_auxiliary_heads or cortical_learning is not False or ablation:
                raise ValueError("Source gains are restricted to unablated read-only scoring")
            source_gains = validate_source_gains(source_gains)
        if read_only_scoring:
            require_quiescent_prediction_credit(self.spiking_language_loop, "read-only language scoring")
        ro = self.dendritic_plateau_readout
        ablation = ablation or {}
        syntax_enabled = (bool(getattr(self, "ba44_syntax_enabled", True))
                          and not ablation.get("ba44", False))
        if syntax_context is None:
            if syntax_enabled:
                syntax_context, syntax_state = self.ba44_syntax_bridge.snn_frame_context(
                    q_vec, prefix, self.decode_token, self.get_vec64)
            else:
                syntax_context = torch.zeros_like(q_vec)
                syntax_state = {"stack_depth": 0, "closure_ready": False,
                                "parent_predicate_open": False}
        syntax_drive = syntax_context.to(q_vec) * float(getattr(self, "ba44_syntax_gain", 0.0))
        syntax_query = F.normalize(q_vec + syntax_drive, p=2, dim=0)
        # Missing response-history slots are empty. At the first target only
        # the current-context slot uses the query; earlier lags remain zero.
        prefix_vectors = [self.get_vec64(t) for t in prefix]
        previous, h_prev, s_emitted = ro.basal_prefix_state(
            syntax_query, prefix_vectors)
        if episodic_votes is None:
            if ablation.get("hippo_pool", False):
                self._last_pool_c_meta = {
                    "status": "disabled_by_ablation", "novelty_da": 0.0,
                    "novelty_da_multiplier": 1.0, "raw_candidates": 0,
                    "retrieval_diagnostics": {"status": "disabled_by_ablation"},
                    "recalled_episode_ids": [], "recall_scores": [],
                    "mesh_source_episode_ids": [],
                }
            else:
                episodic_votes, _ = self._episodic_language_votes(q_vec, prefix)
        episodic_votes = episodic_votes or {}
        if tdr_context_scores is None:
            tdr_context_scores = self._language_tdr_context_scores(
                syntax_query, prefix, episodic_votes,
                enabled=use_tdr_context, ablation=ablation)
        # The TDR proposal bounds the expensive dendritic readout context, but
        # it never bounds the vocabulary decoded by the temporal mesh.
        report = getattr(self, "_last_tdr_report", None)
        if candidate_cols is None and use_tdr_context and report is not None:
            selected = report.get("selected_tokens", ())
            candidate_cols = [int(ro.tok_to_col[int(token)]) for token in selected
                              if int(token) in ro.tok_to_col]
        readout_mask = {name: not bool(ablation.get(name, False)) for name in
                        ("readout_basal", "readout_core", "readout_swr", "readout_bank")}
        basal_logits = ro.logit_scale * ro.predict_next_token_logits(
            *previous, pos, syntax_query, candidate_cols=candidate_cols,
            h_prev=h_prev, s_emitted=s_emitted, channel_mask=readout_mask)
        readout_token_ids = (ro.col_to_tok if candidate_cols is None else
                             [ro.col_to_tok[c] for c in candidate_cols])
        mesh_token_ids = (list(output_token_ids) if output_token_ids is not None else
                          list(self.spiking_language_loop.token_ids) or [int(t) for t in ro.col_to_tok])
        readout_context = (self._language_score_context(readout_token_ids, basal_logits, q_vec)
                           if any(readout_mask.values()) else torch.zeros_like(q_vec))
        episodic_context, episodic_mesh_provenance = self._episodic_mesh_context(
            q_vec, episodic_votes)
        tdr_context = self._language_score_context([], tdr_context_scores, q_vec)
        # CA3 contributes a confidence-weighted cue to the same mesh input.
        # It no longer adds an independent token-logit vector after the mesh.
        ca3_ablated = bool(ablation.get("ca3", False))
        apical_ctx = (None if ca3_ablated else
                      self._language_apical_context(syntax_query))
        apical_context = torch.zeros_like(q_vec)
        apical_resonance = 0.0
        apical_cue_available = False
        apical_trace_status = "ablated" if ca3_ablated else "disabled"
        apical_pole_idx = None
        apical_match_resonance = 0.0
        apical_swr_status = "inactive"
        apical_swr_score_span = 0.0
        apical_swr_logits = torch.empty(0, dtype=torch.float32, device=q_vec.device)
        if apical_ctx is not None:
            apical_trace_status = str(apical_ctx.get("trace_status", "unknown"))
            apical_pole_idx = apical_ctx.get("pole_idx")
            apical_match_resonance = float(apical_ctx.get("resonance", 0.0) or 0.0)
            cue = self._language_apical_cue(apical_ctx, pos)
            apical_cue_available = cue is not None
            if cue is not None:
                cue = torch.as_tensor(cue).detach().to(q_vec).reshape(-1)
                if cue.shape == q_vec.shape and float(cue.norm()) > 0.0:
                    apical_resonance = max(0.0, min(1.0,
                        float(apical_ctx.get("resonance") or 0.0)))
                    # The trace remains the fallback cue. When replay trained
                    # a discriminative apical mapping, route its token-code
                    # context into Mesh instead of bypassing w_swr_dend_out.
                    # The matrix never contributes decoder logits.
                    apical_context = F.normalize(cue, p=2, dim=0) * apical_resonance
                    if ablation.get("readout_swr", False):
                        apical_swr_status = "trace_fallback_swr_ablated"
                    else:
                        apical_code = ro.apical_episode_code(cue)
                        replay_logits = ro.apical_logits(
                            apical_code,
                            gate=float(ro.apical_replay_gain))
                        if replay_logits is None or replay_logits.numel() != len(ro.col_to_tok):
                            apical_swr_status = "trace_fallback_unavailable"
                        else:
                            replay_logits = replay_logits.detach().float()
                            apical_swr_logits = replay_logits
                            if replay_logits.numel():
                                apical_swr_score_span = float(
                                    replay_logits.max() - replay_logits.min())
                            replay_context = self._language_score_context(
                                ro.col_to_tok[:int(replay_logits.numel())],
                                replay_logits, q_vec)
                            if float(replay_context.norm()) > 0.0:
                                apical_context = replay_context * apical_resonance
                                apical_swr_status = "learned_swr_context"
                            else:
                                apical_swr_status = "trace_fallback_no_discriminative_scores"
        # Wave59 experiment: only the already emitted prefix may gate stored CA3
        # context. Preserve cue norm and ordinary runtime arithmetic.
        wave59_reinstatement = None
        wave60_residual = None
        residual_probe = None
        if read_only_scoring and source_gains is None and not ablation:
            from .recall_probe import current_probe
            from .context_reinstatement import ARMS as REINSTATEMENT_ARMS, reinstate_context
            reinstatement_probe = current_probe(self)
            if reinstatement_probe is not None and reinstatement_probe.arm in REINSTATEMENT_ARMS:
                apical_context, wave59_reinstatement = reinstate_context(
                    apical_ctx, prefix, pos, apical_context,
                    ro.w_ca3_attractors, syntax_query, reinstatement_probe.arm)
            from .episodic_residual import ARMS as RESIDUAL_ARMS, residual_context
            if reinstatement_probe is not None and reinstatement_probe.arm in RESIDUAL_ARMS:
                residual_probe = reinstatement_probe
                apical_context, wave60_residual = residual_context(
                    self, residual_probe, apical_ctx, prefix, pos, apical_context,
                    ro.w_ca3_attractors, syntax_query, previous[-1])
        if residual_training is not None:
            from .episodic_residual import residual_context
            passive_apical = apical_context
            residual_probe = residual_training
            apical_context, wave60_residual = residual_context(
                self, residual_probe, apical_ctx, prefix, pos, apical_context,
                ro.w_ca3_attractors, syntax_query, previous[-1],
                agreement_gate=residual_training.agreement_gate)
        # At the first response token, ``previous[-1]`` is the query fallback
        # used by the dendritic readout because no surface token exists yet.
        # The query is already an explicit mesh cue, so do not count that
        # fallback a second time as if it were a previous-token embedding.
        mesh_base_inputs = [syntax_query]
        if prefix:
            mesh_base_inputs.append(previous[-1])
        context_norms = {
            "readout": float(readout_context.norm()),
            "episodic": float(episodic_context.norm()),
            "tdr": float(tdr_context.norm()),
            "ca3": float(apical_context.norm()),
        }
        # Report how concentrated each source's own candidate scores are. These
        # values are diagnostic only: they do not scale cues or decoder logits.
        ca3_score_diagnostics = self._language_score_diagnostics(
            apical_swr_logits, active=apical_swr_status == "learned_swr_context")
        ca3_score_diagnostics.update({
            "status": apical_swr_status,
            "resonance": float(apical_resonance),
            "swr_score_span": float(apical_swr_score_span),
            "score_semantics": "uncalibrated_apical_replay_scores; resonance_scales_mesh_cue",
        })
        source_score_diagnostics = {
            "readout": self._language_score_diagnostics(
                basal_logits, active=any(readout_mask.values())),
            "episodic": self._language_score_diagnostics(
                episodic_votes, active=bool(episodic_votes)),
            "tdr": self._language_score_diagnostics(
                tdr_context_scores, active=bool(tdr_context_scores)),
            "ca3": ca3_score_diagnostics,
        }
        # Retain the original arithmetic exactly in ordinary runtime calls.
        # The explicit experiment scales cues, not upstream candidate addressing.
        source_reliability = {
            "schema": "ziwago.mesh_source_reliability.v1",
            "status": "uncalibrated_unit_cue_passthrough",
            "gate_applied": False,
            "decoder_logit_path": False,
        }
        if source_gains is not None:
            mesh_state, source_reliability = mix_weighted_source_cues(
                q_vec, mesh_base_inputs, readout_context, episodic_context,
                tdr_context, apical_context, source_gains)
        mesh_base_inputs.extend(vector for vector in
                           (readout_context, episodic_context, tdr_context)
                           if float(vector.norm()) > 0.0)
        mesh_inputs = list(mesh_base_inputs)
        if float(apical_context.norm()) > 0.0:
            mesh_inputs.append(apical_context)
        if source_gains is None:
            # Preserve CA3's explicit resonance instead of normalizing it to unity.
            mesh_base_state = torch.stack([
                F.normalize(vector.to(q_vec), p=2, dim=0) for vector in mesh_base_inputs
            ], dim=0).sum(dim=0)
            mesh_state = F.normalize(mesh_base_state + apical_context.to(q_vec), p=2, dim=0)
        if residual_training is not None and residual_training.codec_mode is not None:
            from .codec_residual import qualify
            passive_mesh = F.normalize(mesh_base_state + passive_apical.to(q_vec), p=2, dim=0)
            def rebuild(fraction):
                cue, receipt = residual_context(
                    self, residual_probe, apical_ctx, prefix, pos, passive_apical,
                    ro.w_ca3_attractors, syntax_query, previous[-1],
                    agreement_gate=True, dose_fraction=fraction)
                return F.normalize(mesh_base_state + cue.to(q_vec), p=2, dim=0), receipt
            mesh_state, wave60_residual = qualify(self.temporal_codec, passive_mesh, mesh_state,
                wave60_residual, residual_training.codec_mode, rebuild)
            actual = {}
            token_input = self._transmit_temporal_vector(mesh_state, codec_receipt=actual)
            codec = wave60_residual["codec"]
            if any(actual[k] != codec["selected"][k] for k in actual):
                raise RuntimeError("Counterfactual codec preview differs from native transmission")
            codec["actual"] = actual
            context_norms["ca3"] = wave60_residual["norm_after"]
        else:
            token_input = self._transmit_temporal_vector(mesh_state)
        self._last_mesh_context = {
            "readout_norm": context_norms["readout"],
            "readout_context_candidates": len(readout_token_ids),
            "mesh_decoder_vocabulary": len(mesh_token_ids),
            "episodic_norm": context_norms["episodic"],
            "episodic_candidates": len(episodic_votes),
            "episodic_status": str(getattr(self, "_last_pool_c_meta", {}).get(
                "status", "unknown")),
            "episodic_mesh_provenance": episodic_mesh_provenance,
            "tdr_norm": context_norms["tdr"],
            "tdr_context_candidates": len(tdr_context_scores or {}),
            "ca3_norm": context_norms["ca3"],
            "ca3_resonance": apical_resonance,
            "ca3_match_resonance": apical_match_resonance,
            "ca3_trace_status": apical_trace_status,
            "ca3_pole_idx": apical_pole_idx,
            "ca3_cue_available": apical_cue_available,
            "ca3_swr_status": apical_swr_status,
            "ca3_swr_score_span": apical_swr_score_span,
            "source_score_diagnostics": source_score_diagnostics,
            "source_reliability_contract": source_reliability,
            "input_sources": len(mesh_inputs),
        }
        if wave59_reinstatement is not None:
            self._last_mesh_context["wave59_reinstatement"] = wave59_reinstatement
        if wave60_residual is not None:
            self._last_mesh_context["wave60_residual"] = wave60_residual
        token_concepts = self._language_concept_labels(prefix)
        if basal_logits.numel() > 1:
            token_probs = torch.softmax(basal_logits.detach().float(), dim=0)
            normalized_entropy = float(
                -(token_probs * token_probs.clamp_min(1e-12).log()).sum()
                / math.log(int(token_probs.numel())))
            dwell_value_signal = max(0.0, min(1.0, normalized_entropy))
        else:
            dwell_value_signal = 0.0
        adaptive_dwell_report = {
            "status": "not_applicable", "value_signal": dwell_value_signal,
            "value_signal_source": "normalized_pre_cortical_candidate_entropy",
        }

        def contextual_cortical_step(x):
            nonlocal adaptive_dwell_report
            previous_chemistry_gate = getattr(self, "chemistry_actuation_enabled", True)
            if ablation.get("chemistry", False):
                # The ablation reaches inside IntegratedOrganism too: its
                # modulator bundle becomes state-neutral while measured ATP
                # and natural sleep gating remain intact.
                self.chemistry_actuation_enabled = False
            try:
                life = self._require_life()
                min_dwell = min(int(life.cfg.ticks_per_token),
                                2 if int((syntax_state or {}).get("stack_depth", 0)) > 0 else 1)
                # The public wake API opts into continuation only with
                # complete tick frames. Unlike inference, a plastic window
                # always completes its physiological interval.
                training_window = (include_auxiliary_heads and cortical_learning is True
                                   and getattr(life.cfg, "language_full_window", False))
                extra_windows = (mesh_recovery_extra_windows if training_window or
                                 (not include_auxiliary_heads and cortical_learning is False) else 0)
                if (isinstance(extra_windows, bool) or not isinstance(extra_windows, int)
                        or not 0 <= extra_windows <= 16):
                    raise ValueError(
                        "mesh_recovery_extra_windows must be an integer in [0, 16]")
                result = self._present_language_window(
                    x, concepts=token_concepts, cortical_learning=cortical_learning,
                    hippocampal_learning=hippocampal_learning, dwell_value_signal=dwell_value_signal,
                    min_dwell=min_dwell, extra_windows=extra_windows)
                adaptive_dwell_report = dict(getattr(result, "dwell_telemetry", {}) or {})
                if getattr(self.spiking_language_loop, "requires_language_onset", False):
                    # Boundary only. Do not clear the ongoing physiological state.
                    result.language_onset = pos == 0
                return result
            finally:
                if getattr(getattr(self, "moe_cortex", None), "capture_query_integration", False):
                    self.moe_cortex._query_integration = None
                if ablation.get("chemistry", False):
                    self.chemistry_actuation_enabled = previous_chemistry_gate

        if not mesh_token_ids:
            raise RuntimeError("The temporal mesh decoder has no output token IDs.")
        credit_scope = (without_prediction_credit(self.spiking_language_loop)
                        if read_only_scoring else nullcontext())
        with credit_scope:
            cortical, out = self.spiking_language_loop.step(
                token_input, mesh_token_ids, learn=False, cortical_step=contextual_cortical_step)
        out.presented_input = token_input.detach().clone()
        if adaptive_dwell_report:
            out.dwell_telemetry = adaptive_dwell_report
        cortical = cortical.to(device=token_input.device, dtype=token_input.dtype)
        if ablation.get("spiking", False):
            cortical = torch.zeros_like(cortical)
        l5 = F.normalize(F.adaptive_avg_pool1d(
            out.combined_l5_drive.mean(0).view(1, 1, -1), 64).flatten(), dim=0)
        if residual_probe is not None:
            from .episodic_residual import capture_live
            capture_live(residual_probe, prefix, pos, l5,
                         bool(getattr(self.spiking_language_loop, "last_spike_nonzero", False)))
        if residual_training is not None:
            residual_training.forward(out, prefix, pos, wave60_residual)
        if not include_auxiliary_heads:
            # Production has one decision-bearing output: temporal mesh events
            # decoded over the decoder's complete learned vocabulary. Readout,
            # TDR, CA3, episodic memory and BA44 have already entered the mesh
            # input state above; none can add post-mesh token logits.
            self._language_last_conflict = self._language_conflict_signal(cortical)
            self._language_last_episode_conflict = None
            self._language_last_apical_gate = 0.0
            self.last_chemistry_actuation = {
                "enabled": bool(getattr(self, "neuromodulation_enabled", False)
                                and getattr(self, "chemistry_actuation_enabled", True)
                                and not ablation.get("chemistry", False)),
                "status": "zone_and_mesh_state_modulation",
                "direct_token_logit_actuation": False,
                "context": dict(getattr(self, "_last_mesh_context", {})),
            }
            self._last_ba44_syntax_context = syntax_context.detach()
            self._last_ba44_syntax_state = dict(syntax_state or {})
            self.last_ba44_syntax_report = {
                "enabled": syntax_enabled,
                "status": "context_injected" if syntax_enabled else "disabled",
                "position": int(pos),
                "stack_depth": int((syntax_state or {}).get("stack_depth", 0)),
                "context_norm": float(syntax_context.detach().float().norm()),
                "candidate_logit_modulation": False,
            }
            return {"mesh_decoder": cortical}, out, l5, mesh_token_ids
        self._language_last_conflict = self._language_conflict_signal(cortical)
        self._language_last_episode_conflict = None
        self._language_last_apical_gate = apical_resonance
        readout_logits = basal_logits
        l5 = F.normalize(F.adaptive_avg_pool1d(out.combined_l5_drive.mean(0).view(1, 1, -1), 64).flatten(), dim=0)
        if ablation.get("spiking", False):
            cortical = torch.zeros_like(cortical)
        chemistry_active = (bool(getattr(self, "neuromodulation_enabled", False))
                            and bool(getattr(self, "chemistry_actuation_enabled", True))
                            and not ablation.get("chemistry", False))
        self.last_chemistry_actuation = {
            "enabled": chemistry_active,
            "status": "intrinsic_zone_and_mesh_state_modulation" if chemistry_active else "disabled",
            "direct_token_logit_actuation": False,
            "context": dict(getattr(self, "_last_mesh_context", {})),
        }
        self._last_ba44_syntax_context = syntax_context.detach()
        self._last_ba44_syntax_state = dict(syntax_state or {})
        return {"readout": readout_logits, "spiking": cortical}, out, l5, mesh_token_ids

    # TDR produces a bounded address context for the dendritic cue. Its
    # selected columns never whitelist tokens at the mesh decoder boundary.
    # The context budget and enabled pools are reported per token step.
    tdr_enabled = True
    tdr_candidate_budget = 128
    tdr_pool_a = 64
    tdr_pool_b = 64
    tdr_pool_c = 16
    tdr_pool_c_enabled = True

    def _tdr_index(self):
        from ziwago.cognition.language.tdr import TokenCandidateIndex
        idx = getattr(self, "_tdr_index_cache", None)
        if idx is None or idx.encoder is not self.vsa_encoder:
            idx = TokenCandidateIndex(self.vsa_encoder)
            self._tdr_index_cache = idx
        return idx

    def _episodic_language_votes(self, q_vec, prefix):
        self._last_pool_c_meta = {"status": "disabled", "novelty_da": 0.0,
                                  "novelty_da_multiplier": 1.0, "raw_candidates": 0,
                                  "retrieval_diagnostics": {"status": "disabled"},
                                  "recalled_episode_ids": [], "recall_scores": [],
                                  "mesh_source_episode_ids": []}
        life = getattr(self, "life", None)
        hippo = getattr(life, "hippo", None)
        if hippo is None or not getattr(self, "episodic_token_evidence_enabled", True):
            return {}, "disabled"
        votes, status, retrieval_diagnostics = hippo.language_evidence(
            life._last_hippo, q_vec, prefix, return_diagnostics=True)
        last = getattr(life, "_last_hippo", None)
        hippo_out = getattr(last, "hippo", None)
        novelty_da = max(0.0, float(getattr(hippo_out, "vta_da_burst", 0.0)))
        da_multiplier = min(2.0, 1.0 + 0.5 * novelty_da)
        diagnostics = dict(retrieval_diagnostics or {})
        comparisons = [row for row in diagnostics.get("episode_comparisons", ())
                       if isinstance(row, dict)]
        mesh_source_episode_ids = sorted({
            int(row["dht_episode_id"])
            for row in comparisons
            if row.get("status") == "positive" and row.get("dht_episode_id") is not None
        })
        self._last_pool_c_meta = {"status": status, "novelty_da": novelty_da,
                                  "novelty_da_multiplier": da_multiplier,
                                  "raw_candidates": len(votes),
                                  "retrieval_diagnostics": diagnostics,
                                  "recalled_episode_ids": [
                                      int(value) for value in diagnostics.get(
                                          "recalled_episode_ids", ())],
                                  "recall_scores": [
                                      float(value) for value in diagnostics.get(
                                          "recall_scores", ())],
                                  "mesh_source_episode_ids": mesh_source_episode_ids}
        return {int(token): float(score) * da_multiplier
                for token, score in votes.items()}, status

    @staticmethod
    def _language_score_diagnostics(scores, *, active: bool,
                                    top_k: int = 16) -> dict:
        """Describe score concentration without treating it as calibrated confidence."""
        result = {
            "status": "inactive" if not active else "no_finite_scores",
            "candidate_count": 0,
            "selected_count": 0,
            "top1_softmax_weight": 0.0,
            "normalized_entropy": 0.0,
            "top1_raw_gap": 0.0,
            "selected_score_span": 0.0,
            "score_semantics": "uncalibrated_context_score_distribution",
        }
        if not active:
            return result
        if isinstance(scores, dict):
            values = [float(value) for value in scores.values()
                      if math.isfinite(float(value))]
            values.sort(reverse=True)
            candidate_count = len(values)
            selected = values[:max(1, int(top_k))]
        else:
            value_tensor = torch.as_tensor(scores).detach().float().flatten()
            finite = value_tensor[torch.isfinite(value_tensor)]
            candidate_count = int(finite.numel())
            count = min(max(1, int(top_k)), candidate_count)
            selected = (torch.topk(finite, k=count).values.tolist()
                        if count else [])
        result["candidate_count"] = int(candidate_count)
        if not selected:
            return result
        selected_tensor = torch.as_tensor(selected, dtype=torch.float32)
        weights = torch.softmax(selected_tensor, dim=0)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum()
        count = int(weights.numel())
        result.update({
            "status": "measured_uncalibrated_scores",
            "selected_count": count,
            "top1_softmax_weight": float(weights.max()),
            "normalized_entropy": (float(entropy / math.log(count))
                                   if count > 1 else 0.0),
            "top1_raw_gap": (float(selected_tensor[0] - selected_tensor[1])
                             if count > 1 else 0.0),
            "selected_score_span": float(selected_tensor.max() - selected_tensor.min()),
        })
        return result

    def _language_score_context(self, token_ids, scores, like: torch.Tensor,
                                *, top_k: int = 16) -> torch.Tensor:
        """Turn token evidence into a continuous cue for the mesh input state.

        Evidence never becomes an output logit here. It selects a small weighted
        superposition of token codes that the cortical zones must process.
        """
        # Both mapping and tensor evidence use the same FP32 score semantics,
        # drop nonfinite candidates before flatness/ranking, then break exact
        # score ties by token ID. topk alone does not specify which tied token
        # enters the cue at the cutoff (and NaN may displace a valid score).
        if isinstance(scores, dict):
            ids = [int(token) for token in scores]
            values_tensor = torch.as_tensor(list(scores.values()), dtype=torch.float32)
        else:
            ids = [int(token) for token in token_ids]
            values_tensor = torch.as_tensor(scores).detach().float().flatten()
        if values_tensor.numel() != len(ids) or not ids:
            return torch.zeros_like(like)
        ids_tensor = torch.as_tensor(ids, dtype=torch.long, device=values_tensor.device)
        finite = torch.isfinite(values_tensor)
        values_tensor = values_tensor[finite]
        ids_tensor = ids_tensor[finite]
        if not values_tensor.numel():
            return torch.zeros_like(like)
        if values_tensor.numel() > 1 and bool(torch.all(values_tensor == values_tensor[0])):
            return torch.zeros_like(like)
        count = min(max(1, int(top_k)), values_tensor.numel())
        # Use a bounded top-k plus the next score to detect a tie spanning
        # the cutoff. Only a crossing tie requires scanning all equal-score
        # IDs: take the smallest IDs, not the backend's arbitrary top-k ties.
        # Sort the resulting small candidate set by ID, then stable descending
        # score to make the accumulation order deterministic as well.
        if count < values_tensor.numel():
            leading = torch.topk(values_tensor, k=count + 1)
            cutoff = leading.values[count - 1]
            if bool(cutoff > leading.values[count]):
                candidates = leading.indices[:count]
            else:
                better = leading.indices[leading.values > cutoff]
                tied = torch.nonzero(values_tensor == cutoff, as_tuple=False).flatten()
                need = count - better.numel()
                low_ids = torch.topk(ids_tensor[tied], k=need, largest=False).indices
                candidates = torch.cat((better, tied[low_ids]))
        else:
            candidates = torch.arange(values_tensor.numel(), device=values_tensor.device)
        by_id = candidates[torch.argsort(ids_tensor[candidates], stable=True)]
        by_score = torch.argsort(values_tensor[by_id], descending=True, stable=True)
        selected = by_id[by_score]
        ids = ids_tensor[selected].tolist()
        value_tensor = values_tensor[selected].to(like.device)
        weights = torch.softmax(value_tensor, dim=0)
        vectors = []
        kept_weights = []
        for token_id, weight in zip(ids, weights):
            try:
                vector = self.get_vec64(int(token_id)).detach().to(like).reshape(-1)
            except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
                continue
            if vector.shape == like.shape and float(vector.norm()) > 0.0:
                vectors.append(F.normalize(vector, p=2, dim=0))
                kept_weights.append(weight)
        if not vectors:
            return torch.zeros_like(like)
        weight_tensor = torch.stack(kept_weights)
        weight_tensor = weight_tensor / weight_tensor.sum().clamp_min(1e-12)
        context = torch.stack(vectors, dim=0).transpose(0, 1) @ weight_tensor
        return F.normalize(context, p=2, dim=0)

    def _episodic_mesh_context(self, q_vec: torch.Tensor,
                               votes: Dict[int, float]) -> tuple[torch.Tensor, dict]:
        """Adapt episode continuation evidence into one pre-mesh context cue.

        Stable episode IDs and their retrieval scores remain attached as
        provenance. The cue is processed by the zones and mesh; it is never a
        parallel decoder-logit source.
        """
        cue = self._language_score_context([], votes, q_vec)
        meta = dict(getattr(self, "_last_pool_c_meta", {}) or {})
        return cue, {
            "recalled_episode_ids": list(meta.get("recalled_episode_ids", ())),
            "recall_scores": list(meta.get("recall_scores", ())),
            "mesh_source_episode_ids": list(meta.get("mesh_source_episode_ids", ())),
            "candidate_token_count": len(votes),
            "cue_norm": float(cue.detach().float().norm()),
            "retrieval_status": str(meta.get("status", "unknown")),
        }

    def _language_tdr_context_scores(self, query: torch.Tensor, prefix: List[int],
                                     memory: Dict[int, float], *,
                                     enabled: bool = True,
                                     ablation: Optional[Dict[str, bool]] = None) -> Dict[int, float]:
        """Use TDR as an address/context source, never as a decoder whitelist."""
        ablation = ablation or {}
        ro = self.dendritic_plateau_readout
        if (not enabled or not bool(getattr(self, "tdr_enabled", False))
                or not ro.col_to_tok):
            self._last_tdr_report = None
            return {}
        chemistry_enabled = (not ablation.get("chemistry", False)
                             and bool(getattr(self, "neuromodulation_enabled", False))
                             and bool(getattr(self, "chemistry_actuation_enabled", True)))
        gains = self.neuromodulatory_gains() if chemistry_enabled else {}
        # Do not erase a preceding valid TDR receipt merely because a new
        # chemical-reference admission failed before the retrieval attempt.
        self._last_tdr_report = None
        budget_gain = float(gains.get("retrieval_budget_gain", 1.0))
        budget = max(1, int(round(int(self.tdr_candidate_budget) * budget_gain)))
        pool_a = max(1, int(round(int(self.tdr_pool_a) * budget_gain)))
        pool_b = max(1, int(round(int(self.tdr_pool_b) * budget_gain)))
        pool_c_enabled = (bool(getattr(self, "tdr_pool_c_enabled", True))
                          and not ablation.get("hippo_pool", False))
        pool_c = max(0, min(16, int(getattr(self, "tdr_pool_c", 16)))) if pool_c_enabled else 0
        proposal = self._tdr_index().propose(
            query, prefix, ro.col_to_tok, budget=budget,
            pool_a=pool_a, pool_b=pool_b, pool_c=pool_c,
            pool_c_scores=memory if pool_c_enabled else {}, pool_c_prior=1.0)
        self._last_tdr_report = proposal.report
        self._last_tdr_report["role"] = "mesh_context_address"
        self._last_tdr_report["decoder_whitelist"] = False
        self._last_tdr_report["budget_gain"] = budget_gain
        pool_c_meta = getattr(self, "_last_pool_c_meta", {})
        self._last_tdr_report["pool_c_novelty_da"] = float(
            pool_c_meta.get("novelty_da", 0.0))
        self._last_tdr_report["pool_c_novelty_da_multiplier"] = float(
            pool_c_meta.get("novelty_da_multiplier", 1.0))
        self._last_tdr_report["pool_c_retrieval"] = dict(
            pool_c_meta.get("retrieval_diagnostics", {}))
        return {int(token): float(score) for token, score in
                dict(proposal.report.get("context_scores", {})).items()}

    def _language_token_distribution(self, q_vec: torch.Tensor, prefix: List[int], pos: int,
                                     use_tdr: bool = True, credit_observer=None,
                                     ablation: Optional[Dict[str, bool]] = None,
                                     capture_channel_norms: bool = False,
                                     mesh_recovery_extra_windows: int = 0,
                                     source_gains: Optional[Dict[str, float]] = None):
        """Decode one token from the temporal mesh over its full learned vocabulary.

        TDR, readout, syntax and episodic retrieval provide input context. The
        mesh decoder is the only source of candidate logits; no post-mesh score
        fusion, syntax bias or EOS offset is applied.
        """
        if source_gains is not None and (ablation or not use_tdr):
            raise ValueError("Cue-gain experiment cannot combine route ablations")
        require_quiescent_prediction_credit(self.spiking_language_loop, "language token distribution")
        ro = self.dendritic_plateau_readout
        ablation = ablation or {}
        decoder_tokens = list(self.spiking_language_loop.token_ids)
        if not decoder_tokens:
            raise RuntimeError(
                "The mesh decoder has no learned vocabulary; train the new architecture first.")
        self._last_tdr_report = None
        memory, recall_status = self._episodic_language_votes(q_vec, prefix)
        if ablation.get("hippo_pool", False):
            memory, recall_status = {}, "disabled_by_ablation"
            self._last_pool_c_meta = {
                **dict(getattr(self, "_last_pool_c_meta", {}) or {}),
                "status": "disabled_by_ablation",
                "mesh_source_episode_ids": [],
            }
        syntax_enabled = (bool(getattr(self, "ba44_syntax_enabled", True))
                          and not ablation.get("ba44", False))
        if syntax_enabled:
            syntax_context, syntax_state = self.ba44_syntax_bridge.snn_frame_context(
                q_vec, prefix, self.decode_token, self.get_vec64)
        else:
            syntax_context = torch.zeros_like(q_vec)
            syntax_state = {"stack_depth": 0, "closure_ready": False,
                            "parent_predicate_open": False}
        tdr_query = F.normalize(
            q_vec + float(getattr(self, "ba44_syntax_gain", 0.0)) * syntax_context.to(q_vec),
            p=2, dim=0)
        # Compute proposal once for telemetry and pass its address cue into the
        # shared component path so training and inference see the same signals.
        tdr_context_scores = self._language_tdr_context_scores(
            tdr_query, prefix, memory, enabled=use_tdr, ablation=ablation)
        # TDR addresses a bounded dendritic context. Its selected columns help
        # construct the mesh input but do not constrain mesh decoder outputs.
        report = getattr(self, "_last_tdr_report", None) or {}
        candidate_cols = [int(ro.tok_to_col[int(token)])
                          for token in report.get("selected_tokens", ())
                          if int(token) in ro.tok_to_col]
        if not use_tdr or not bool(getattr(self, "tdr_enabled", False)):
            candidate_cols = None
        components, out, l5, _ = self._language_token_components(
            q_vec, prefix, pos, candidate_cols=candidate_cols,
            syntax_context=syntax_context, syntax_state=syntax_state,
            cortical_learning=False, ablation=ablation,
            episodic_votes=memory, tdr_context_scores=tdr_context_scores,
            use_tdr_context=False,
            include_auxiliary_heads=False, output_token_ids=decoder_tokens,
            mesh_recovery_extra_windows=mesh_recovery_extra_windows,
            **({"source_gains": source_gains} if source_gains is not None else {}))
        logits = components["mesh_decoder"]
        logits_are_tensor = isinstance(logits, torch.Tensor)
        logits_width_ok = (logits_are_tensor and logits.ndim == 1
                           and int(logits.numel()) == len(decoder_tokens))
        logits_finite = bool(torch.isfinite(logits).all().item()) if logits_width_ok else False
        if not logits_width_ok or not logits_finite:
            failure_status = ("invalid_logits_shape" if not logits_width_ok
                              else "non_finite_logits")
            ledger = {
                "position": int(pos), "prefix": list(prefix), "stage": "mesh_decoder",
                "ablation": dict(ablation), "candidate_count": 0,
                "learned_vocabulary_count": len(decoder_tokens),
                "mesh_event_available": False, "decision_status": failure_status,
                "argmax_token_id": None,
                "winner": None,
                "winner_semantics": "decoder_argmax_unavailable",
                "decision": {"status": failure_status, "selected_token_id": None,
                             "branch_token_ids": [], "surface_token_ids": [],
                             "committed": False},
                "spike_count": float(out.spike_count_window.sum()),
                "l5_norm": float(l5.norm()),
                "adaptive_dwell": dict(getattr(out, "dwell_telemetry", {}) or {}),
            }
            evidence_trace = getattr(self, "last_token_evidence_trace", None)
            if evidence_trace is not None:
                evidence_trace.append(ledger)
                if len(evidence_trace) > 512:
                    del evidence_trace[:-512]
            self.last_chemistry_actuation["evidence_ledger"] = ledger
            empty_logits = torch.empty(0, dtype=torch.float32, device=q_vec.device)
            return [], empty_logits, out, l5
        conflict = self._language_conflict_signal(logits)
        self._language_last_conflict = conflict
        self._language_last_episode_conflict = None
        self._language_last_apical_gate = 0.0
        conflict_trace = getattr(self, "_language_conflict_trace", None)
        if conflict_trace is not None:
            conflict_trace.append(conflict)
        # Conflict remains telemetry; it cannot reject or replace mesh output.
        self._language_conflict_streak = 0
        self._language_abstain_requested = False
        channel_stats = {
            "range": float(logits.max() - logits.min()) if logits.numel() else 0.0,
            "winner_contribution": float(logits.max()) if logits.numel() else 0.0,
            "winner_without": None,
            "changed_winner": None,
        }
        loop = self.spiking_language_loop
        ordered = decoder_tokens == list(loop.token_ids)
        if (logits.numel() and len(decoder_tokens) == int(logits.numel())
                and (ordered or all(int(token) in loop.token_to_col for token in decoder_tokens))):
            rate_slice = slice(loop.pattern_feature_dim, loop.pattern_feature_dim + loop.rate_feature_dim)
            rate_features = loop.decoder_input(loop.last_features)[rate_slice]
            rate_weights = loop.w_projector[rate_slice, :]
            if not ordered:
                rate_columns = torch.tensor(
                    [loop.token_to_col[int(token)] for token in decoder_tokens],
                    dtype=torch.long, device=loop.w_projector.device)
                rate_weights = rate_weights.index_select(1, rate_columns)
            rate_logits = (rate_features.to(rate_weights) @ rate_weights).to(rate_features)
            winner_index = int(logits.argmax().item())
            without_rate_index = int((logits - rate_logits).argmax().item())
            channel_stats.update({
                "rate_component_logit_l2_norm": float(rate_logits.detach().float().norm()),
                "rate_component_winner_value": float(rate_logits[winner_index]),
                "winner_without_rate": int(decoder_tokens[without_rate_index]),
                "rate_changes_argmax": without_rate_index != winner_index,
            })
        feature_telemetry = self.spiking_language_loop.feature_component_telemetry()
        channel_stats.update({
            "zonal_spikes": int(getattr(loop, "last_zonal_spike_count", 0)),
            "mesh_winners": int(getattr(loop, "last_mesh_winner_count", 0)),
            "physical_ticks": len(getattr(loop, "last_mesh_vector_tick_ids", ())),
            "pattern_direction_norm": feature_telemetry["pattern_direction_norm"],
            "temporal_rate_profile_norm": feature_telemetry[
                "temporal_rate_profile_norm"],
            "temporal_rate_profile": feature_telemetry["temporal_rate_profile"],
        })
        if "trace_control" in feature_telemetry:
            channel_stats["coincidence"] = {
                name: feature_telemetry[name] for name in (
                    "architecture", "trace_control", "afferent_norm", "history_norm",
                    "transition_norm", "population_norm")}
        if capture_channel_norms:
            channel_stats["logit_l2_norm"] = float(logits.detach().float().norm())
            channel_stats["logit_rms"] = float(logits.detach().float().square().mean().sqrt())
        mesh_event_frames = []
        for frame in tuple(getattr(out, "zone_event_frames", ())):
            frame_telemetry = dict(getattr(frame, "recurrent_telemetry", {}) or {})
            mesh_event_frames.append({
                "tick_id": int(getattr(frame, "tick_id", -1)),
                "active_zone_ids": list(getattr(frame, "active_zone_ids", ())),
                "zone_channels": list(frame_telemetry.get("zone_channels", ())),
                "global_chemistry": dict(frame_telemetry.get("global_chemistry", {})),
                "mesh_phasic_da_enabled": frame_telemetry.get("mesh_phasic_da_enabled"),
                "synaptic_mesh": dict(frame_telemetry.get("synaptic_mesh", {})),
            })
        ledger = {
            "position": int(pos), "prefix": list(prefix), "stage": "mesh_decoder",
            "ablation": dict(ablation), "channels": {"mesh_decoder": channel_stats},
            "spike_count": float(out.spike_count_window.sum()),
            "l5_norm": float(l5.norm()),
            "adaptive_dwell": dict(getattr(out, "dwell_telemetry", {}) or {}),
            "candidate_count": len(decoder_tokens),
            "learned_vocabulary_count": len(decoder_tokens),
            "recall": recall_status,
            "memory_context_tokens": sorted(memory, key=lambda t: (-memory[t], t))[:16],
            "memory_context_norm": float(getattr(self, "_last_mesh_context", {}).get(
                "episodic_norm", 0.0)),
            "tdr": dict(self._last_tdr_report or {}),
            "context": dict(getattr(self, "_last_mesh_context", {})),
            "mesh_event_frames": mesh_event_frames,
            "mesh_event_available": bool(getattr(
                self.spiking_language_loop, "last_spike_nonzero", False)),
            "decision_status": ("decoder_event_available" if bool(getattr(
                self.spiking_language_loop, "last_spike_nonzero", False)
            ) else "no_mesh_event"),
            "argmax_token_id": decoder_tokens[int(logits.argmax().item())],
            "winner": decoder_tokens[int(logits.argmax().item())] if logits.numel() else None,
            "winner_semantics": "decoder_argmax_not_committed_selection",
            "decision": {"status": "unselected_distribution",
                         "selected_token_id": None, "branch_token_ids": [],
                         "surface_token_ids": [], "committed": False},
        }
        from .recall_probe import current_probe, competition_receipt, physical_receipt
        native_probe = current_probe(self)
        if native_probe is not None:
            if native_probe.capture_context_discrimination:
                from .trainer_handoff import data_sha256
                presented = getattr(out, "presented_input", None)
                ledger["wave50_discrimination"] = {
                    "presented_mesh_input_sha256": (data_sha256(presented)
                        if isinstance(presented, torch.Tensor) else None),
                    "raw_mesh_scores_sha256": (data_sha256(logits)
                        if ledger["mesh_event_available"] and bool(torch.isfinite(logits).all()) else None),
                }
            ledger["wave49_competition"] = competition_receipt(
                logits, decoder_tokens, self.eos_token_id, ledger["mesh_event_available"])
            ledger["wave49_physical"] = physical_receipt(getattr(out, "zone_event_frames", ()))
        evidence_trace = getattr(self, "last_token_evidence_trace", None)
        if evidence_trace is not None:
            evidence_trace.append(ledger)
            if len(evidence_trace) > 512:
                del evidence_trace[:-512]
        if self._last_tdr_report is not None:
            tdr_norm = float(getattr(self, "_last_mesh_context", {}).get("tdr_norm", 0.0))
            self._last_tdr_report["context_injected"] = tdr_norm > 0.0
            self._last_tdr_report["context_norm"] = tdr_norm
        self.last_chemistry_actuation["evidence_ledger"] = ledger
        self.last_chemistry_actuation["retrieval_budget"] = int(
            (self._last_tdr_report or {}).get("budget", 0))
        self.last_chemistry_actuation["retrieval_budget_gain"] = float(
            (self._last_tdr_report or {}).get("budget_gain", 1.0))
        if credit_observer is not None and logits.numel():
            credit_observer(decoder_tokens, logits, components, self.last_chemistry_actuation)
        return decoder_tokens, logits, out, l5
    def teacher_forced_likelihood(self, prompt: str, reference: str, *,
                                  ablation: Optional[Dict[str, bool]] = None,
                                  top_k: int = 5, use_tdr: bool = True,
                                  native_trace_diagnostics: bool = False,
                                  source_gains: Optional[Dict[str, float]] = None) -> dict:
        # Explicit probe only; never auto-load calibrated gains into runtime.
        gain_kwargs = {}
        if source_gains is not None:
            if not native_trace_diagnostics or ablation or not use_tdr:
                raise ValueError("Cue-gain experiment requires native trace and unablated routes")
            source_gains = validate_source_gains(source_gains)
            gain_kwargs = {"source_gains": source_gains}
        with self.evaluation_context():
            start_tick = int(self.chemistry.tick) if native_trace_diagnostics else None
            ro = self.dendritic_plateau_readout
            targets = self.encode_text(reference)
            if not targets or len(targets) > ro.max_pos:
                return {"available": False, "reason": "Reference is empty or exceeds the positional window."}
            # Content references exclude the learned stop symbol: this method
            # measures a separate termination position. Otherwise it scores
            # fictitious continuation after EOS and may score EOS twice.
            if self.eos_token_id in targets:
                return {"available": False,
                        "reason": "Reference must contain content only, without EOS."}
            if any(int(target) not in self.spiking_language_loop.token_to_col for target in targets):
                return {"available": False,
                        "reason": "Reference is not present in the learned mesh decoder vocabulary."}
            q_raw = self.compute_stimulus_vec64(self.encode_text(prompt))
            # Match production's one-tick fast prefill and mesh-only route.
            q_vec, poles, _ = self._prepare_language_query(
                prompt, q_raw, use_ngrams=False, fast=True)
            q_vec = self._decoder_query(q_vec, poles)
            nll, errors, topk_hits, candidate_misses = 0.0, 0, 0, 0
            scored_token_count = 0
            eventless_token_count = 0
            spike_norm_sum, l5_norm_sum, projector_norm_sum = 0.0, 0.0, 0.0
            predicted_token_ids = []
            token_rank_trace = []
            channel_norm_sums: Dict[str, float] = {}
            channel_range_sums: Dict[str, float] = {}
            channel_changed_winner: Dict[str, int] = {}
            channel_measurement_counts: Dict[str, int] = {}
            pool_c_active_steps = 0
            pool_c_candidate_count = 0
            pool_c_selected_count = 0
            tdr_context_injected_steps = 0
            tdr_context_norm_sum = 0.0
            pool_c_novelty_multiplier_sum = 0.0
            pool_c_measurement_steps = 0
            tdr_target_address_hits = 0
            tdr_target_address_steps = 0

            def record_pool_c_measurement() -> None:
                nonlocal pool_c_active_steps, tdr_context_injected_steps
                nonlocal pool_c_candidate_count, pool_c_selected_count
                nonlocal tdr_context_norm_sum, pool_c_novelty_multiplier_sum
                nonlocal pool_c_measurement_steps
                report = getattr(self, "_last_tdr_report", None)
                if not isinstance(report, dict):
                    return
                candidates = int(report.get("pool_c_candidates", 0))
                pool_c_candidate_count += candidates
                pool_c_selected_count += int(report.get("pool_c_selected", 0))
                pool_c_active_steps += int(candidates > 0)
                tdr_context_injected_steps += int(bool(report.get("context_injected", False)))
                tdr_context_norm_sum += float(report.get("context_norm", 0.0))
                pool_c_novelty_multiplier_sum += float(
                    report.get("pool_c_novelty_da_multiplier", 1.0))
                pool_c_measurement_steps += 1

            def record_tdr_target_address(target_token: int) -> None:
                nonlocal tdr_target_address_hits, tdr_target_address_steps
                report = getattr(self, "_last_tdr_report", None)
                if not use_tdr or not isinstance(report, dict):
                    return
                addressed = {int(token) for token in report.get("selected_tokens", ())}
                tdr_target_address_steps += 1
                tdr_target_address_hits += int(int(target_token) in addressed)

            def record_channel_measurement() -> None:
                trace = getattr(self, "last_token_evidence_trace", None)
                if not isinstance(trace, list) or not trace:
                    return
                ledger = trace[-1]
                channels = ledger.get("channels", {}) if isinstance(ledger, dict) else {}
                if not isinstance(channels, dict):
                    return
                for name, stats in channels.items():
                    if not isinstance(stats, dict):
                        continue
                    norm_value, range_value = stats.get("logit_l2_norm"), stats.get("range")
                    if (not isinstance(norm_value, (int, float))
                            or not math.isfinite(float(norm_value))
                            or not isinstance(range_value, (int, float))
                            or not math.isfinite(float(range_value))):
                        continue
                    channel_norm_sums[name] = channel_norm_sums.get(name, 0.0) + float(norm_value)
                    channel_range_sums[name] = channel_range_sums.get(name, 0.0) + float(
                        range_value)
                    changed = stats.get("changed_winner")
                    if isinstance(changed, bool):
                        channel_changed_winner[name] = channel_changed_winner.get(name, 0) + int(changed)
                    channel_measurement_counts[name] = channel_measurement_counts.get(name, 0) + 1

            for pos, target in enumerate(targets):
                candidate_tokens, logits, out, l5 = self._language_token_distribution(
                    q_vec, targets[:pos], pos, use_tdr=use_tdr, ablation=ablation,
                    capture_channel_norms=True, **gain_kwargs)
                record_pool_c_measurement()
                record_tdr_target_address(target)
                record_channel_measurement()
                evaluated_tokens = candidate_tokens
                latest_ledger = ((getattr(self, "last_token_evidence_trace", []) or [{}])[-1])
                event_available = bool(
                    latest_ledger.get("mesh_event_available", False)
                    and logits.numel() and len(candidate_tokens) == int(logits.numel()))
                scored_token_count += int(event_available)
                target_present = target in candidate_tokens
                target_local_col = candidate_tokens.index(target) if target_present else -1
                target_score = (float(logits[target_local_col].detach().float().item())
                                if event_available and target_present else None)
                # Equal logits rank by their original vocabulary column, as
                # in native argmax and the free-generation selection below.
                target_rank = (1 + int((logits > logits[target_local_col]).sum()
                                       + (logits[:target_local_col] == logits[target_local_col]).sum())
                               if target_score is not None else None)
                if not event_available:
                    eventless_token_count += 1
                    token_nll = 0.0
                    winner_is_target = False
                    target_ranked = False
                    top_token_ids = []
                    predicted_token_ids.append(None)
                elif not target_present:
                    candidate_misses += 1
                    token_nll = -math.log(1e-12)
                    winner_is_target = False
                    target_ranked = False
                    top_count = min(5, int(logits.numel()))
                    top_indices = _native_ranked_indices(logits, top_count)
                    top_token_ids = [int(evaluated_tokens[int(index)]) for index in top_indices]
                    predicted_token_ids.append(int(candidate_tokens[int(logits.argmax().item())]))
                else:
                    local_col = target_local_col
                    token_nll = -float(logits.log_softmax(0)[local_col])
                    winner_is_target = int(logits.argmax()) == local_col
                    topk = min(max(1, int(top_k)), int(logits.numel()))
                    target_ranked = target_rank <= topk
                    top_count = min(5, int(logits.numel()))
                    top_indices = _native_ranked_indices(logits, top_count)
                    top_token_ids = [int(evaluated_tokens[int(index)]) for index in top_indices]
                    predicted_token_ids.append(int(candidate_tokens[int(logits.argmax().item())]))
                if event_available:
                    nll += token_nll
                    errors += int(not winner_is_target)
                    topk_hits += int(target_ranked)
                token_rank_trace.append({
                    "position": int(pos), "gold_token_id": int(target),
                    "gold_token": self.decode_token(int(target)),
                    "target_in_dendritic_bank": int(target) in ro.tok_to_col,
                    "target_in_mesh_vocabulary": target_present,
                    "mesh_event_available": event_available,
                    "decision_status": ("scored" if event_available else
                                        str(latest_ledger.get("decision_status", "no_mesh_event"))),
                    "candidate_count": len(evaluated_tokens),
                    "learned_vocab_count": len(self.spiking_language_loop.token_ids),
                    "target_rank_in_evaluated_distribution": target_rank,
                    "target_logit": target_score,
                    "target_nll": (token_nll if event_available else None),
                    "correct_top1": (winner_is_target if event_available else None),
                    "correct_top_k": (target_ranked if event_available else None),
                    "top5_token_ids": top_token_ids,
                    "top5_tokens": [self.decode_token(token_id) for token_id in top_token_ids],
                    "decoder_mode": "mesh_full_learned_vocabulary",
                    "tdr_context_mode": (getattr(self, "_last_tdr_report", {}).get("mode")
                                          if use_tdr and isinstance(
                                              getattr(self, "_last_tdr_report", None), dict)
                                          else "disabled"),
                })
                if native_trace_diagnostics:
                    from ..cognition.language.eos_objective import native_eos_row
                    token_rank_trace[-1].update(
                        predicted_token_id=predicted_token_ids[-1],
                        is_eos_target=int(target)==self.eos_token_id,
                        raw_eos=native_eos_row(candidate_tokens,logits,self.eos_token_id,eventful=event_available),
                        physical_tick_ids=[int(f.tick_id) for f in out.zone_event_frames])
                    if source_gains is not None:
                        token_rank_trace[-1]["source_reliability"] = copy.deepcopy(
                            self._last_mesh_context["source_reliability_contract"])
                spike_norm_sum += float(out.combined_spikes.detach().float().norm().item())
                l5_norm_sum += float(l5.detach().float().norm().item())
                projector_norm_sum += float(getattr(
                    self.spiking_language_loop, "last_feature_norm", 0.0))
            termination = {"available": False, "reason": "EOS is outside the learned vocabulary or positional window."}
            if (self.eos_token_id in self.spiking_language_loop.token_to_col
                    and len(targets) < ro.max_pos):
                candidate_tokens, logits, termination_out, _ = self._language_token_distribution(
                    q_vec, targets, len(targets), use_tdr=use_tdr, ablation=ablation,
                    capture_channel_norms=True, **gain_kwargs)
                record_pool_c_measurement()
                record_tdr_target_address(self.eos_token_id)
                record_channel_measurement()
                latest_ledger = ((getattr(self, "last_token_evidence_trace", []) or [{}])[-1])
                event_available = bool(
                    latest_ledger.get("mesh_event_available", False)
                    and logits.numel() and len(candidate_tokens) == int(logits.numel()))
                eos_missing = self.eos_token_id not in candidate_tokens
                eos_col = candidate_tokens.index(self.eos_token_id) if not eos_missing else -1
                winner = candidate_tokens[int(logits.argmax())] if event_available else None
                termination = {
                    "available": True, "decision_available": event_available,
                    "decision_status": ("scored" if event_available else
                                        str(latest_ledger.get("decision_status", "no_mesh_event"))),
                    "position": len(targets), "target_token": self.eos_token_id,
                    "target_in_dendritic_bank": self.eos_token_id in ro.tok_to_col,
                    "winner_token": winner,
                    "correct": (winner == self.eos_token_id if event_available else None),
                    "candidate_miss": bool(eos_missing),
                    "target_nll": (-math.log(1e-12) if eos_missing else
                                   -float(logits.log_softmax(0)[eos_col]))
                    if event_available else None,
                }
                if native_trace_diagnostics:
                    from ..cognition.language.eos_objective import native_eos_row
                    termination.update(raw_eos=native_eos_row(candidate_tokens,logits,self.eos_token_id,
                                                               eventful=event_available),
                                       physical_tick_ids=[int(f.tick_id) for f in termination_out.zone_event_frames])
                    if source_gains is not None:
                        termination["source_reliability"] = copy.deepcopy(
                            self._last_mesh_context["source_reliability_contract"])
            extra = ({"measured_physical_ticks": int(self.chemistry.tick)-start_tick,
                      "start_physical_tick": start_tick} if native_trace_diagnostics else {})
            return {**extra, **gain_kwargs, "available": True, "nll_sum": nll,
                    "mean_nll": nll / scored_token_count if scored_token_count else None,
                    "token_count": len(targets), "target_token_count": len(targets),
                    "scored_token_count": scored_token_count,
                    "eventless_token_count": eventless_token_count,
                    "event_coverage": scored_token_count / max(1, len(targets)),
                    "token_errors": errors,
                    "top1_accuracy": (1.0 - errors / scored_token_count
                                      if scored_token_count else None),
                    "top_k": max(1, int(top_k)),
                    "top_k_accuracy": (topk_hits / scored_token_count
                                       if scored_token_count else None),
                    "predicted_token_ids": predicted_token_ids,
                    "token_rank_trace": token_rank_trace,
                    "feature_norms": {"spike_sum": spike_norm_sum, "l5_sum": l5_norm_sum,
                                      "spike_mean": spike_norm_sum / max(1, len(targets)),
                                      "l5_mean": l5_norm_sum / max(1, len(targets)),
                                      "projector_mean": projector_norm_sum / max(1, len(targets))},
                    "channel_logit_telemetry": {
                        name: {"steps": count,
                               "mean_l2_norm": channel_norm_sums[name] / count,
                               "mean_logit_range": channel_range_sums[name] / count,
                               "leave_one_channel_out_winner_change_rate": (
                                   channel_changed_winner.get(name, 0) / count
                                   if name in channel_changed_winner else None)}
                        for name, count in channel_measurement_counts.items() if count > 0},
                    "candidate_misses": candidate_misses,
                    "pool_c_active_steps": pool_c_active_steps,
                    "pool_c_candidate_count": pool_c_candidate_count,
                    "pool_c_selected_count": pool_c_selected_count,
                    "tdr_context_injected_steps": tdr_context_injected_steps,
                    "tdr_target_address_hits": tdr_target_address_hits,
                    "tdr_target_address_steps": tdr_target_address_steps,
                    "tdr_target_address_recall": (
                        tdr_target_address_hits / max(1, tdr_target_address_steps)),
                    "tdr_mean_context_norm": (
                        tdr_context_norm_sum / max(1, pool_c_measurement_steps)),
                    "pool_c_mean_novelty_multiplier": (
                        pool_c_novelty_multiplier_sum / max(1, pool_c_measurement_steps)),
                    "pool_c_measurement_steps": pool_c_measurement_steps,
                    "use_tdr": bool(use_tdr),
                    "ablation": dict(ablation or {}),
                    "feature_norms_are_preactivation": True,
                    "termination": termination,
                    "measurement": "teacher_forced_decoder_distribution_before_repetition_controls"}

    # ------------------------------------------------------------------
    # ТРЁХФАКТОРНОЕ ОБУЧЕНИЕ ЧЕРЕЗ НЕЙРОМЕДИАТОРЫ (DA / ACh / NE / 5-HT) + SON
    # ------------------------------------------------------------------
    @staticmethod
    def _training_pair_id(pair: TokenizedDialogPair) -> str:
        identity = (pair.source_dataset + "\0" + ",".join(map(str, pair.stimulus_ids))
                    + "\0" + ",".join(map(str, pair.response_ids)))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]

    def _language_learning_gain(self) -> float:
        return min(2.2, float(self.life.modulator_bundle(self)["f_mod"]) * 2.2)

    def _language_credit_receipt(self, pair_id, prefix, target_token, q_vec, cortical_out, update,
                                 *, address=None, episode_end=False):
        """One provenance and loss contract for an initial or deferred presentation."""
        loss, available, status = None, None, "not_computed_by_scope"
        if update is not None:
            available = int(update.get("mesh_winner_count",
                                       self.spiking_language_loop.last_mesh_winner_count)) > 0
            if update.get("updated") and update.get("loss") is not None:
                status, loss = "scored", float(update["loss"])
            elif update.get("skip_reason") == "no_mesh_winner_event" and update.get("loss") is None:
                status = "eventless"
            else:
                status = "not_updated"
        cue = getattr(cortical_out, "presented_input", None)
        source = "mesh_presented_input"
        if not isinstance(cue, torch.Tensor):
            cue, source = q_vec, "query_fallback_compatibility"
        from ..cognition.language.event_address import locate
        return cue, dict(pair_id=str(pair_id), target_position=len(prefix),
                         target_token_id=int(target_token), prefix_ids=list(map(int, prefix)),
                         predicted_before_update=(update or {}).get("predicted_before_update"),
                         cue_source=source, mesh_event_available=available,
                         loss_status=status, loss=loss,
                         **locate(address, len(prefix), episode_end=episode_end))

    def train_wave_with_neuromodulator_reward(self, pairs: List[TokenizedDialogPair],
                                             wave_idx: int = 1,
                                             training_modules=None, *,
                                             query_preparation_mode: str = "native",
                                             mesh_recovery_extra_windows: int = 0) -> Dict[str, object]:
        if query_preparation_mode not in self.QUERY_PREPARATION_MODES:
            raise ValueError("Unknown training query preparation mode")
        options = {} if query_preparation_mode == "native" else dict(query_preparation_mode=query_preparation_mode)
        life = getattr(self, "life", None)
        if type(mesh_recovery_extra_windows) is not int or not 0 <= mesh_recovery_extra_windows <= 16:
            raise ValueError("mesh_recovery_extra_windows must be an integer in [0, 16]")
        if mesh_recovery_extra_windows:
            if not getattr(getattr(life, "cfg", None), "language_full_window", False):
                raise ValueError("Plastic recovery requires complete temporal frames")
            training_modules = self._normalize_training_modules(training_modules)
            if "spiking" not in training_modules:
                raise ValueError("Plastic recovery requires spiking training")
            options["mesh_recovery_extra_windows"] = mesh_recovery_extra_windows
        if life is None:
            return self._train_wave_with_neuromodulator_reward(
                pairs, wave_idx, training_modules=training_modules, **options)
        previous = life.training_active
        life.training_active = True
        try:
            result = self._train_wave_with_neuromodulator_reward(
                pairs, wave_idx, training_modules=training_modules, **options)
            result["organism"] = life.telemetry(self)
            result["chemistry_actuation"] = dict(self.last_chemistry_actuation)
            return result
        finally:
            life.training_active = previous

    def _train_wave_with_neuromodulator_reward(
        self,
        pairs: List[TokenizedDialogPair],
        wave_idx: int = 1,
        training_modules=None,
        *, query_preparation_mode: str = "native", mesh_recovery_extra_windows: int = 0,
    ) -> Dict[str, object]:
        """Обучает синаптические матрицы организма на волне диалоговых пар `(Stimulus A -> Response B)`
        с модуляцией от биологических нейромедиаторов (`DA`, `ACh`, `NE`, `5-HT`, `ATP`) и удаляет сырые пары после записи!"""
        t0 = time.perf_counter()
        selected_modules = self._normalize_training_modules(training_modules)
        from .token_balance import current_training_scope
        token_scope = current_training_scope(self)
        if token_scope is not None and "spiking" not in selected_modules:
            raise ValueError("Wave50 credit scope requires native spiking learning")
        learn_dendritic = "dendritic" in selected_modules
        learn_spiking = "spiking" in selected_modules
        if learn_spiking:
            self.spiking_language_loop.validate_online_learning()
        learn_ba44 = "ba44" in selected_modules
        learn_onset = "onset" in selected_modules
        learn_hippocampus = "hippocampus" in selected_modules
        needs_token_updates = learn_dendritic or learn_spiking or learn_hippocampus
        scope_report = sorted(selected_modules)
        empty_wave = {"pairs": 0, "tokens": 0, "tokens_trained": 0,
                      "pair_training_statuses": [],
                      "pair_training_status_counts": {
                          "observed": 0, "partially_trained": 0, "fully_trained": 0},
                      "dendritic_pairs_trained": 0, "dendritic_tokens_trained": 0,
                      "spiking_token_updates": 0, "physiology_blocked_pairs": 0,
                      "spiking_feature_nonzero_tokens": 0,
                      "spiking_neural_spike_tokens": 0,
                      "spiking_zonal_event_tokens": 0,
                      "spiking_mesh_winner_tokens": 0,
                      "spiking_eventless_tokens": 0,
                      "spiking_recovery_extra_windows": 0,
                      "spiking_recovered_tokens": 0,
                      "spiking_zonal_spike_count": 0,
                      "spiking_mesh_winner_count": 0,
                      "spiking_feature_norm_sum": 0.0,
                      "spiking_readout_update_norm_sum": 0.0,
                      "spiking_readout_applied_delta_norm_sum": 0.0,
                      "spiking_mesh_vector_encoder_update_norm_sum": 0.0,
                      "spiking_mesh_vector_encoder_applied_delta_norm_sum": 0.0,
                      "spiking_temporal_encoder_update_norm_sum": 0.0,
                      "spiking_temporal_encoder_applied_delta_norm_sum": 0.0,
                      "synaptic_mesh_update_norm_sum": 0.0,
                      "synaptic_mesh_da_phasic_mean": None, "synaptic_mesh_da_phasic_ticks": 0,
                      "synaptic_mesh_recurrent_nmda_gain_mean": None,
                      "synaptic_mesh_recurrent_nmda_gain_ticks": 0,
                      "readout_token_updates": 0, "protected_core_token_updates": 0,
                      "readout_step_limited": 0, "readout_max_effective_gain": 0.0, "readout_step_factor_sum": 0.0, "readout_step_factor_max": 0.0,
                      "response_tokens_trained": 0, "eos_targets_trained": 0,
                      "bank_token_updates": 0, "bank_token_rejections": 0, "bank_backtracking_steps": 0,
                 "bank_limited_mask_updates": 0, "bank_update_tokens_requested": 0,
                 "bank_update_tokens_selected": 0, "bank_gradient_entries_selected": 0,
                 "bank_memory_budget_rejections": 0, "bank_capacity_rejections": 0,
                 "bank_objective_rejections": 0, "bank_no_signal_rejections": 0,
                 "bank_other_rejections": 0, "bank_pruned_entries": 0,
                 "ba44_connector_updates": 0,
                 "onset_pairs_trained": 0, "hippocampal_episodes_trained": 0,
                 "hippocampal_episode_store_attempts": 0,
                 "module_updates": {"dendritic_pairs": 0, "spiking_tokens": 0,
                                    "ba44_connectors": 0,
                                    "onset_pairs": 0, "hippocampal_episodes": 0,
                                    },
                 "training_modules": scope_report,
                 "chemistry_role": "dynamic_modulator_not_language_content",
                 "chemistry_actuation_enabled": bool(
                     getattr(self, "chemistry_actuation_enabled", True))}
        if not getattr(self, "learning_enabled", True):
            return {**empty_wave, "learning_disabled": True}
        pairs = [p for p in pairs if getattr(p, "split", "train") == "train" and p.response_ids]
        if not pairs:
            return empty_wave
        require_quiescent_prediction_credit(self.spiking_language_loop, "new supervised learning wave")
        token_vocab = getattr(self, "_id_to_token_raw", None)
        if not isinstance(token_vocab, dict) or not token_vocab:
            raise RuntimeError("Training requires the organism's loaded token vocabulary")
        for pair_index, pair in enumerate(pairs):
            if not getattr(pair, "is_final", True) and len(pair.response_ids) < 2:
                raise ValueError("An intermediate response window must contain at least two BPEs")
            for field_name in ("stimulus_ids", "response_ids"):
                token_ids = getattr(pair, field_name, None)
                if not isinstance(token_ids, list) or any(
                        not isinstance(token_id, int) or isinstance(token_id, bool)
                        or token_id < 0 or token_id not in token_vocab
                        for token_id in token_ids):
                    raise ValueError(
                        f"Training pair {pair_index} {field_name} contains token IDs "
                        "outside the loaded vocabulary")
        if any(len(p.response_ids) >= self.dendritic_plateau_readout.max_pos for p in pairs):
            raise ValueError("Training responses must leave a positional slot for EOS.")
        if any(self.eos_token_id in p.response_ids for p in pairs):
            raise ValueError("Training response_ids must contain content only, without EOS.")
        if any(not math.isfinite(p.quality_reward_hint) or p.quality_reward_hint < 0 for p in pairs):
            raise ValueError("Training quality must be finite and nonnegative.")
        pair_training_statuses: List[Dict[str, object]] = []
        pair_record_indices: List[Optional[int]] = []
        requested_status_modules = sorted(selected_modules)
        life = getattr(self, "life", None)
        effective_gate = (float(life.modulator_bundle(self)["f_mod"])
                          if life is not None else float(self.chemistry.f_mod()))
        if life is not None and effective_gate <= 0.0:
            self.step(self.compute_stimulus_vec64(pairs[0].stimulus_ids), life.cfg.ticks_per_token)
            blocked_statuses = [{
                "pair_index": index, "source": pair.source_dataset,
                "pair_id": self._training_pair_id(pair),
                "requested_modules": requested_status_modules,
                "module_updates": {name: 0 for name in requested_status_modules},
                "completed_modules": [], "training_status": "observed",
                "dendritic_target_positions": 0,
                "dendritic_bank_updates": 0,
                "episode_trace_status": None,
                "token_credit_receipts": [],
                "reason": "plasticity_gate_closed_before_pair_updates",
            } for index, pair in enumerate(pairs)]
            return {**empty_wave, "pair_training_statuses": blocked_statuses,
                    "pair_training_status_counts": {
                        "observed": len(blocked_statuses),
                        "partially_trained": 0, "fully_trained": 0},
                    "physiology_blocked_pairs": len(pairs),
                    "plasticity_gate": effective_gate,
                    "observed_bpe_tokens": sum(len(p.stimulus_ids) + len(p.response_ids) for p in pairs)}
        readout = self.dendritic_plateau_readout
        # The shared output vocabulary is prepared only for modules that score
        # language targets. BA44/onset/episodic-only ablations must not gain
        # random readout columns as an accidental side effect.
        if learn_dendritic:
            for pair in pairs:
                for tid in pair.response_ids:
                    readout._ensure_token_col(tid)
                if getattr(pair, "is_final", True):
                    readout._ensure_token_col(self.eos_token_id)
        if learn_spiking:
            # The temporal mesh owns the output vocabulary. The dendritic
            # readout is an input-context source and can intentionally hold
            # only a small address bank; using its columns as decoder targets
            # silently turns that bank into an output whitelist during local
            # SLL learning.
            self.spiking_language_loop.ensure_tokens(sorted(self._id_to_token_raw))
        # The local readout receives only contextual training evidence.
        # Prepare its gather once per wave, after vocabulary registration.
        # Reordered or incomplete vocabularies retain the general alignment.
        loop = self.spiking_language_loop
        aligned_ids = readout.col_to_tok.copy() if learn_dendritic else []
        aligned_cols = None
        if learn_dendritic and learn_spiking and all(t in loop.token_to_col for t in aligned_ids):
            aligned_cols = torch.tensor([loop.token_to_col[t] for t in aligned_ids], dtype=torch.long)
        updates_before = self.spiking_language_loop.total_updates
        spiking_feature_nonzero_tokens = 0
        spiking_neural_spike_tokens = 0
        spiking_zonal_event_tokens = 0
        spiking_mesh_winner_tokens = 0
        spiking_eventless_tokens = 0
        spiking_recovery_extra_windows = spiking_recovered_tokens = 0
        spiking_zonal_spike_count = 0
        spiking_mesh_winner_count = 0
        spiking_feature_norm_sum = 0.0
        spiking_readout_update_norm_sum = 0.0
        spiking_readout_applied_delta_norm_sum = 0.0
        spiking_mesh_vector_encoder_update_norm_sum = 0.0
        spiking_mesh_vector_encoder_applied_delta_norm_sum = 0.0
        spiking_temporal_encoder_update_norm_sum = 0.0
        spiking_temporal_encoder_applied_delta_norm_sum = 0.0
        synaptic_mesh_update_norm_sum = 0.0
        mesh_da_phasic_sum = 0.0
        mesh_da_phasic_ticks = 0
        synaptic_mesh_recurrent_nmda_gain_weighted_sum = 0.0
        synaptic_mesh_recurrent_nmda_gain_ticks = 0
        spiking_mesh_time_resolved_credit_tokens = 0
        spiking_mesh_time_resolved_credit_ticks = 0

        auxiliary_batch_items: List[List[torch.Tensor]] = []
        dend_batch_pair_indices: List[int] = []
        memory_query_vecs: List[torch.Tensor] = []
        hippocampal_episodes = 0
        hippocampal_episode_store_attempts = 0

        onset_q_vecs: List[torch.Tensor] = []
        onset_first_ids: List[int] = []
        dend_batch_items: List[Tuple[torch.Tensor, List[torch.Tensor], List[int], float, List[int], List[int]]] = []

        da_levels: List[float] = []
        ach_levels: List[float] = []
        f_mods: List[float] = []
        raw_f_mods: List[float] = []
        ba44_updates = 0
        ba44_cos_sum = 0.0
        ba44_cos_count = 0
        ba44_lr_sum = 0.0
        ba44_context_tokens = 8
        wave_tokens = 0
        physiology_blocked_pairs = 0

        for pair_index, pair in enumerate(pairs):
            pair_status: Dict[str, object] = {
                "pair_index": pair_index,
                "source": pair.source_dataset,
                "pair_id": hashlib.sha256(
                    (pair.source_dataset + "\0" + ",".join(map(str, pair.stimulus_ids))
                     + "\0" + ",".join(map(str, pair.response_ids))).encode("utf-8")
                ).hexdigest()[:20],
                "requested_modules": requested_status_modules,
                "module_updates": {name: 0 for name in requested_status_modules},
                "completed_modules": [],
                "training_status": "observed",
                "dendritic_target_positions": 0,
                "dendritic_bank_updates": 0,
                "episode_trace_status": None,
                "token_credit_receipts": [],
            }
            pair_training_statuses.append(pair_status)
            pair_record_indices.append(None)
            pair_spiking_updates_before = self.spiking_language_loop.total_updates
            s_ids = pair.stimulus_ids
            r_ids = pair.response_ids
            is_final = getattr(pair, "is_final", True)
            continuation = getattr(pair, "is_continuation", False)
            pair_status.update(is_final=is_final, is_continuation=continuation)
            if continuation and learn_onset:
                pair_status["requested_modules"] = [m for m in requested_status_modules if m != "onset"]
            # These are organism-level training counters in both runtime
            # compositions. The integrated `life` path changes physiology,
            # not whether an observed training pair/token is counted.
            wave_tokens += len(s_ids) + len(r_ids)
            self.total_tokens_trained += len(s_ids) + len(r_ids)
            self.total_pairs_trained += 1

            q_vec = self.compute_stimulus_vec64(s_ids)
            r_vec = self.compute_stimulus_vec64(r_ids)

            life = getattr(self, "life", None)
            if life is None:
                sem_align = float(torch.dot(q_vec, r_vec).item())
                rpe = (pair.quality_reward_hint - float(self.chemistry.s.da)) + 0.45 * max(0.0, sem_align + 0.3)
                living = self.measure_living_state()
                chem_state = self.chemistry.update(**living, rpe=rpe, dt_ms=1.0)
                self.chemistry.s.lactate = max(0.85, self.chemistry.s.lactate)
                raw_f_mod = float(self.chemistry.f_mod(energy_ok=1.0))
                f_mod = max(0.25, min(2.2, raw_f_mod * 2.2))
            else:
                rpe = life.training_reward(self, pair.quality_reward_hint)
                chem_state = self.chemistry.s
                applied_bundle = life.modulator_bundle(self)
                raw_f_mod = float(self.chemistry.f_mod(energy_ok=1.0))
                f_mod = min(2.2, float(applied_bundle["f_mod"]) * 2.2)

            da_levels.append(chem_state.da)
            ach_levels.append(chem_state.ach)
            f_mods.append(f_mod)
            raw_f_mods.append(raw_f_mod)
            self.cumulative_da_reward += rpe

            # Provenance is observed training data, never reverse-invented from weights.
            if learn_hippocampus:
                pair_record_indices[-1] = self._record_observed_training_pair({
                    "prompt": self.decode_tokens(s_ids).strip(),
                    "response": self.decode_tokens(r_ids).strip(),
                    "source": pair.source_dataset, "split": "train", "status": "observed",
                    "is_continuation": continuation, "is_final": is_final,
                    "pair_id": pair_status["pair_id"],
                    "training_status": "observed",
                    "observed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })
            prompt = self.decode_tokens(s_ids).strip()
            q_vec, poles, _ = self._prepare_language_query(
                prompt, q_vec, use_ngrams=self.use_ngrams, fast=True,
                hippocampal_learning_override=learn_hippocampus,
                query_preparation_mode=query_preparation_mode)
            q_vec = self._decoder_query(q_vec, poles)
            # Store the same query pole that inference passes to episodic
            # retrieval after _prepare_language_query has resolved clauses.
            memory_query = q_vec.detach().clone()
            episode_query_ca3_prediction: Optional[torch.Tensor] = None
            episode_query_hippo_state: Optional[Dict[str, torch.Tensor]] = None
            episode_query_context: Optional[torch.Tensor] = None
            episode_query_da_tag = 0.0
            if learn_hippocampus and life is not None:
                # Match the same post-query/motor hippocampal state that the
                # first free-run token uses before its cortical step.
                hippo_tick = getattr(life, "_last_hippo", None)
                query_prediction = getattr(hippo_tick, "predicted_next", None)
                if isinstance(query_prediction, torch.Tensor) and query_prediction.numel():
                    episode_query_ca3_prediction = query_prediction.detach().float().clone()
                hippo_state = getattr(hippo_tick, "hippo", None)
                if hippo_state is not None and all(
                        isinstance(getattr(hippo_state, name, None), torch.Tensor)
                        for name in ("ec", "dg", "ca3")):
                    episode_query_hippo_state = {
                        name: getattr(hippo_state, name).detach().float().clone()
                        for name in ("ec", "dg", "ca3")
                    }
                    episodic_core = getattr(getattr(life, "hippo", None), "episodic", None)
                    query_context = getattr(episodic_core, "_context_ema", None)
                    if isinstance(query_context, torch.Tensor):
                        episode_query_context = query_context.detach().float().clone()
                    episode_query_da_tag = float(getattr(
                        getattr(hippo_tick, "arbiter", None), "novelty_da", 0.0))
            auxiliary_items: List[torch.Tensor] = []
            response_targets = [*r_ids, self.eos_token_id] if is_final else list(r_ids)
            episode_concepts = self._language_concept_labels([*s_ids, *r_ids])
            token_gates = []
            token_positions = enumerate(response_targets) if needs_token_updates else ()
            for pos, target_token in token_positions:
                prefix = response_targets[:pos]
                memory_votes = self._episodic_language_votes(q_vec, prefix)[0]
                episode_credit = None
                if token_scope is not None and token_scope.episodic_contrast is not None:
                    from ..cognition.language.episodic_credit import credit_control
                    # Snapshot native retrieval BEFORE the prediction; the
                    # teacher token is used only to admit local training.
                    episode_credit = credit_control(
                        target_token, self.eos_token_id, memory_votes,
                        self._last_pool_c_meta.get("retrieval_diagnostics", {}),
                        enabled=token_scope.episodic_contrast)
                is_episode_end = pos == len(response_targets) - 1
                components, cortical_out, l5, mesh_token_ids = self._language_token_components(
                    q_vec, prefix, pos,
                    # The same full organism route serves training and generation;
                    # plasticity is controlled separately from the tick pathway.
                    cortical_learning=bool(learn_spiking),
                    hippocampal_learning=bool(learn_hippocampus),
                    episodic_votes=memory_votes,
                    **({"mesh_recovery_extra_windows":mesh_recovery_extra_windows}
                       if mesh_recovery_extra_windows else {}),
                )
                if life is not None:
                    f_mod = self._language_learning_gain()
                    if f_mod <= 0.0:
                        # This token was explicitly aborted by the learning gate;
                        # no pending teaching operation may survive that decision.
                        _PREDICTIONS.pop(self.spiking_language_loop, None)
                        break
                token_gates.append(f_mod)
                if learn_spiking:
                    feature_norm = float(self.spiking_language_loop.last_features.detach().float().norm())
                    spiking_feature_nonzero_tokens += int(feature_norm > 0.0)
                    zonal_spikes = int(self.spiking_language_loop.last_zonal_spike_count)
                    mesh_winners = int(self.spiking_language_loop.last_mesh_winner_count)
                    spiking_zonal_event_tokens += int(zonal_spikes > 0)
                    spiking_mesh_winner_tokens += int(mesh_winners > 0)
                    spiking_eventless_tokens += int(mesh_winners == 0)
                    extra = int((getattr(cortical_out, "dwell_telemetry", None) or {}).get(
                        "recovery_extra_windows_used", 0))
                    spiking_recovery_extra_windows += extra
                    spiking_recovered_tokens += int(extra > 0 and mesh_winners > 0)
                    spiking_zonal_spike_count += zonal_spikes
                    spiking_mesh_winner_count += mesh_winners
                    # Preserve the old field name for report compatibility,
                    # but make its meaning a real mesh-winner event.
                    spiking_neural_spike_tokens += int(mesh_winners > 0)
                    spiking_feature_norm_sum += feature_norm
                    # Wave50's explicit owner-bound experiment may damp the
                    # lower-error token class. It never replaces a forward
                    # prediction or increases the current physiological gain.
                    token_control = (token_scope.control(target_token, self.eos_token_id, f_mod)
                                     if token_scope is not None else None)
                    spiking_update = self.spiking_language_loop.learn(
                        cortical_out, target_token, mesh_token_ids,
                        task_modulation=(token_control["applied_gain"]
                                         if token_control is not None else f_mod),
                        modulators=self.modulator_bundle(),
                        **({"contrastive_fraction": episode_credit["requested_fraction"]}
                           if episode_credit is not None and episode_credit["requested_fraction"] > 0 else {}))
                    spiking_readout_update_norm_sum += float(
                        spiking_update.get("readout_update_norm", 0.0))
                    spiking_readout_applied_delta_norm_sum += float(
                        spiking_update.get("readout_applied_delta_norm", 0.0))
                    spiking_mesh_vector_encoder_update_norm_sum += float(
                        spiking_update.get("mesh_vector_encoder_update_norm", 0.0))
                    spiking_mesh_vector_encoder_applied_delta_norm_sum += float(
                        spiking_update.get("mesh_vector_encoder_applied_delta_norm", 0.0))
                    spiking_temporal_encoder_update_norm_sum += float(
                        spiking_update.get("temporal_encoder_update_norm", 0.0))
                    spiking_temporal_encoder_applied_delta_norm_sum += float(
                        spiking_update.get("temporal_encoder_applied_delta_norm", 0.0))
                    synaptic_mesh_update_norm_sum += float(
                        spiking_update.get("mesh_update_norm", 0.0))
                    nmda_gain_mean = spiking_update.get("mesh_recurrent_nmda_gain_mean")
                    mesh_da_phasic_sum += float(spiking_update.get("mesh_da_phasic_sum", 0.0))
                    mesh_da_phasic_ticks += int(spiking_update.get("mesh_da_phasic_ticks", 0))
                    nmda_gain_ticks = int(spiking_update.get(
                        "mesh_recurrent_nmda_gain_ticks", 0))
                    if nmda_gain_mean is not None and nmda_gain_ticks > 0:
                        synaptic_mesh_recurrent_nmda_gain_weighted_sum += (
                            float(nmda_gain_mean) * nmda_gain_ticks)
                        synaptic_mesh_recurrent_nmda_gain_ticks += nmda_gain_ticks
                    mesh_credit_ticks = int(spiking_update.get("mesh_credit_event_ticks", 0))
                    spiking_mesh_time_resolved_credit_tokens += int(mesh_credit_ticks > 0)
                    spiking_mesh_time_resolved_credit_ticks += mesh_credit_ticks
                else:
                    spiking_update = None
                replay_cue, learning_receipt = self._language_credit_receipt(
                    pair_status["pair_id"], prefix, target_token, q_vec, cortical_out, spiking_update,
                    address=getattr(pair, "event_address", None), episode_end=is_episode_end)
                current_loss = learning_receipt["loss"]
                audit_receipt = dict(learning_receipt)
                if token_scope is not None:
                    # Audit only: replay/hippocampal admission keeps the
                    # original native receipt and unscaled pre-update NLL.
                    audit_receipt["wave50_balance"] = token_scope.consume(
                        token_control, learning_receipt, spiking_update)
                if episode_credit is not None:
                    audit_receipt["wave52_credit"] = {
                        **episode_credit, "native_credit": spiking_update.get("wave52_contrastive_credit"),
                        "readout_applied_delta_norm": spiking_update.get("readout_applied_delta_norm")}
                pair_status["token_credit_receipts"].append(audit_receipt)
                if life is not None and learn_hippocampus:
                    hippocampal_episode_store_attempts += int(is_episode_end)
                    language_episode = None
                    if is_episode_end:
                        language_episode = {
                            "query": memory_query.detach().clone(),
                            "target_ids": list(response_targets),
                            "key": ":".join(str(int(t)) for t in
                                            (*s_ids, -1, *response_targets)),
                            "learning_receipt": dict(learning_receipt),
                        }
                        if episode_query_ca3_prediction is not None:
                            language_episode["query_ca3_prediction"] = episode_query_ca3_prediction
                        if episode_query_hippo_state is not None:
                            language_episode["hippocampal_address_state"] = {
                                name: value.detach().clone()
                                for name, value in episode_query_hippo_state.items()
                            }
                            if episode_query_context is not None:
                                language_episode["hippocampal_address_state"]["context"] = (
                                    episode_query_context.detach().clone())
                            language_episode["query_da_tag"] = episode_query_da_tag
                    stored_episode = life.record_credit(
                        self, replay_cue, cortical_out, current_loss,
                        concepts=episode_concepts,
                        language_episode=language_episode,
                        learning_receipt=learning_receipt,
                        store_hippocampus=is_episode_end and learn_hippocampus)
                    hippocampal_episodes += int(stored_episode)
                    if stored_episode and "hippocampus" in pair_status["module_updates"]:
                        pair_status["module_updates"]["hippocampus"] += 1
                if learn_dendritic:
                    scores = components["spiking"].detach().flatten()
                    if (aligned_cols is not None and mesh_token_ids == loop.token_ids
                            and readout.col_to_tok == aligned_ids and scores.numel() == len(mesh_token_ids)):
                        aligned = scores.index_select(0, aligned_cols.to(scores.device))
                    else:
                        aligned = self._align_mesh_scores_to_readout(scores, mesh_token_ids, readout.col_to_tok)
                    auxiliary_items.append(aligned)
            if "spiking" in pair_status["module_updates"]:
                pair_status["module_updates"]["spiking"] = max(
                    0, self.spiking_language_loop.total_updates - pair_spiking_updates_before)
            if needs_token_updates and len(token_gates) != len(response_targets):
                physiology_blocked_pairs += 1
                continue
            f_mod = min(token_gates) if token_gates else f_mod
            if learn_ba44:
                ba44_lr = (self.ba44_syntax_bridge.BRIDGE_LR
                           * min(1.0, max(0.0, f_mod / 2.2))
                           * min(1.0, float(pair.quality_reward_hint) / 2.0))
                bridge_result = self.ba44_syntax_bridge.learn_observed_transitions(
                    q_vec, r_ids, self.get_vec64,
                    lr=ba44_lr if f_mod > 0.0 and pair.quality_reward_hint > 0.0 else 0.0,
                    context_tokens=ba44_context_tokens)
                ba44_updates += int(bridge_result["updates"])
                pair_status["module_updates"]["ba44"] = int(bridge_result["updates"])
                for example in bridge_result["examples"]:
                    ba44_cos_sum += float(example["cos_after"])
                    ba44_cos_count += 1
                    ba44_lr_sum += float(example["lr"])
            if learn_dendritic and len(auxiliary_items) != len(response_targets):
                physiology_blocked_pairs += 1
                continue
            if learn_dendritic:
                memory_query_vecs.append(memory_query)
                auxiliary_batch_items.append(auxiliary_items)

            # 2. Трёхфакторное обучение синаптического моста завязки ответа (Q(A) -> первые 2 токена B)
            if learn_onset and self.use_ngrams and not continuation:
                onset_q_vecs.append(q_vec * (f_mod if life is not None else 1.0))
                onset_first_ids.append(r_ids[0])
                pair_status["module_updates"]["onset"] = 1

            r_vecs_seq = [self.get_vec64(tid) for tid in response_targets]
            p_strip_s = " .,!?;:'()[]{}" + chr(34)
            stop_s = self.CONTENT_STOP
            s_content = [
                tid for tid in s_ids
                if len(self.decode_token(tid).strip(p_strip_s)) >= 3
                and self.decode_token(tid).strip(p_strip_s).lower() not in stop_s
            ] or s_ids
            r_content = [
                tid for tid in r_ids
                if len(self.decode_token(tid).strip(p_strip_s)) >= 3
                and self.decode_token(tid).strip(p_strip_s).lower() not in stop_s
            ] or r_ids
            if learn_dendritic:
                dend_batch_items.append(
                    (q_vec, r_vecs_seq, response_targets, f_mod * pair.quality_reward_hint, s_content, r_content)
                )
                dend_batch_pair_indices.append(pair_index)

            if learn_onset and not continuation and len(r_ids) >= 2:
                t0_id, t1_id = r_ids[:2]
                op_map = self.onset_pair_synapses.setdefault(t0_id, {})
                op_map[t1_id] = min(5.0, op_map.get(t1_id, 0.0) + 0.65 * f_mod)
                op_key = (t0_id, t1_id)
                if op_key in self.onset_pair_ctx_vec:
                    self.onset_pair_ctx_vec[op_key] = F.normalize(
                        0.75 * self.onset_pair_ctx_vec[op_key] + 0.25 * q_vec, p=2, dim=-1)
                else:
                    self.onset_pair_ctx_vec[op_key] = q_vec

            # 3. Трёхфакторное обучение дендритных проводимостей внутри ответа B, модулированное Q(A) и дофамином f_mod!
            for pos in range(len(response_targets) - 1
                             if learn_onset and (self.use_ngrams or not hasattr(self, "life")) else 0):
                cur = response_targets[pos]
                nxt = response_targets[pos + 1]

                bg_map = self.synaptic_bigram_g.setdefault(cur, {})
                bg_map[nxt] = min(4.5, bg_map.get(nxt, 0.0) + 0.45 * f_mod)

                if pos >= 1:
                    prev1 = r_ids[pos - 1]
                    tg_map = self.synaptic_trigram_g.setdefault((prev1, cur), {})
                    tg_map[nxt] = min(5.5, tg_map.get(nxt, 0.0) + 0.78 * f_mod)

                    # Обновляем синаптический вектор контекста вопроса mu_{prev1, cur, nxt} (пластическое усреднение Хебба):
                    t_key = (prev1, cur, nxt)
                    if t_key in self.synaptic_trigram_ctx:
                        self.synaptic_trigram_ctx[t_key] = F.normalize(
                            0.80 * self.synaptic_trigram_ctx[t_key] + 0.20 * q_vec, p=2, dim=-1
                        )
                    elif len(self.synaptic_trigram_ctx) < 450_000:
                        self.synaptic_trigram_ctx[t_key] = q_vec

                if pos >= 2 and len(self.synaptic_fourgram_g) < 350_000:
                    prev2 = r_ids[pos - 2]
                    prev1 = r_ids[pos - 1]
                    fg_map = self.synaptic_fourgram_g.setdefault((prev2, prev1, cur), {})
                    fg_map[nxt] = min(6.0, fg_map.get(nxt, 0.0) + 0.92 * f_mod)

        # 3B. Векторизованное пакетное обучение матрицы 8,192 дендритных NMDA-ветвей и двунаправленного CA3
        readout_stats = (self.dendritic_plateau_readout.imprint_response_batch_vectorized(
            dend_batch_items, auxiliary_logits=auxiliary_batch_items, memory_query_vecs=memory_query_vecs)
            if learn_dendritic else {
                key: empty_wave[key] for key in (
                    "readout_token_updates", "protected_core_token_updates", "readout_step_limited",
                    "readout_max_effective_gain", "readout_step_factor_sum", "readout_step_factor_max",
                    "bank_token_updates", "bank_token_rejections", "bank_backtracking_steps",
                    "bank_limited_mask_updates", "bank_update_tokens_requested",
                    "bank_update_tokens_selected", "bank_gradient_entries_selected",
                    "bank_memory_budget_rejections", "bank_capacity_rejections",
                    "bank_objective_rejections", "bank_no_signal_rejections",
                    "bank_other_rejections", "bank_pruned_entries",
                )})
        pair_readout_stats = readout_stats.get("pair_training_stats", [])
        for item_index, pair_index in enumerate(dend_batch_pair_indices):
            if item_index >= len(pair_readout_stats):
                continue
            item_stats = pair_readout_stats[item_index]
            if 0 <= pair_index < len(pair_training_statuses):
                pair_status = pair_training_statuses[pair_index]
                pair_status["module_updates"]["dendritic"] = int(
                    item_stats.get("readout_token_updates", 0))
                pair_status["dendritic_target_positions"] = int(
                    item_stats.get("target_positions", 0))
                pair_status["dendritic_bank_updates"] = int(
                    item_stats.get("bank_token_updates", 0))
                pair_status["episode_trace_status"] = item_stats.get(
                    "episode_trace_status")
        readout_stats.pop("pair_training_stats", None)

        # 4. Пакетное обновление матрицы инициации ответа W_stimulus_to_onset [64, 50257]
        if learn_onset and onset_q_vecs:
            with torch.no_grad():
                q_mat_on = torch.stack(onset_q_vecs)  # [N, 64]
                onset = self._materialize_onset_matrix(q_mat_on.device)
                f_t = torch.tensor(onset_first_ids, dtype=torch.long, device=onset.device)
                q_mat_on = q_mat_on.to(onset.device)
                onset.index_add_(1, f_t, q_mat_on.t() * 0.35)
                uniq_f = torch.unique(f_t)
                onset.index_copy_(
                    1, uniq_f, F.normalize(onset.index_select(1, uniq_f), p=2, dim=0)
                )


        trained_pair_count = len(pairs)
        # Уничтожаем ссылки на входной пакет пар — в памяти остаются ТОЛЬКО веса!
        del pairs

        elapsed = max(1e-4, time.perf_counter() - t0)
        # ── Давление сна от бута активности ────────────────────────────────────
        # Аденозин накапливается не по тику, а за bout активности: тик внутри
        # волны — это единица обработки, а бут — это ~минуты биологического
        # времени непрерывной работы. Без бутового члена гейт пластичности
        # H(θ_S−S) недостижим в любом разумном числе тиков (τ_аденозина — часы),
        # и сон как фаза организма не существует вовсе.
        bout_activity = self.measure_living_state()["activity"]
        if not hasattr(self, "life"):
            self.chemistry.s.ado = min(
                1.0, float(self.chemistry.s.ado)
                + bout_activity * float(self.chemistry.cfg.ado_bout_gain))
        status_counts = {"observed": 0, "partially_trained": 0, "fully_trained": 0}
        for index, pair_status in enumerate(pair_training_statuses):
            module_updates = pair_status["module_updates"]
            requested = pair_status["requested_modules"]
            completed = [name for name in requested if int(module_updates.get(name, 0)) > 0]
            pair_status["completed_modules"] = completed
            if not completed:
                training_status = "observed"
            elif len(completed) == len(requested):
                training_status = "fully_trained"
            else:
                training_status = "partially_trained"
            pair_status["training_status"] = training_status
            status_counts[training_status] += 1
            record_index = pair_record_indices[index] if index < len(pair_record_indices) else None
            if record_index is not None:
                self._upgrade_training_record_status(record_index, training_status)
        return {
            "wave_idx": wave_idx,
            "pairs": trained_pair_count,
            "pair_training_statuses": pair_training_statuses,
            "pair_training_status_counts": status_counts,
            "pair_training_status_definition": (
                "fully_trained means each requested module reported at least one local update "
                "for this pair; it does not mean target mastery"),
            "tokens": wave_tokens,
            "training_modules": scope_report,
            "chemistry_role": "dynamic_modulator_not_language_content",
            "chemistry_actuation_enabled": bool(
                getattr(self, "chemistry_actuation_enabled", True)),
            "chemistry_actuation": dict(self.last_chemistry_actuation),
            "physiology_blocked_pairs": physiology_blocked_pairs,
            "tokens_trained": wave_tokens,
            "bout_activity": round(float(bout_activity), 6),
            "sleep_pressure": round(float(self.chemistry.s.ado), 6),
            "awake": bool(self.chemistry.is_awake),
            "dendritic_pairs_trained": len(dend_batch_items),
            "dendritic_tokens_trained": sum(len(item[2]) for item in dend_batch_items),
            "response_tokens_trained": sum(len(item[2]) - int(item[2][-1] == self.eos_token_id)
                                           for item in dend_batch_items),
            "eos_targets_trained": sum(item[2][-1] == self.eos_token_id for item in dend_batch_items),
            "spiking_token_updates": self.spiking_language_loop.total_updates - updates_before,
            "spiking_feature_nonzero_tokens": spiking_feature_nonzero_tokens,
            "spiking_neural_spike_tokens": spiking_neural_spike_tokens,
            "spiking_zonal_event_tokens": spiking_zonal_event_tokens,
            "spiking_mesh_winner_tokens": spiking_mesh_winner_tokens,
            "spiking_eventless_tokens": spiking_eventless_tokens,
            "spiking_recovery_extra_windows": spiking_recovery_extra_windows,
            "spiking_recovered_tokens": spiking_recovered_tokens,
            "spiking_zonal_spike_count": spiking_zonal_spike_count,
            "spiking_mesh_winner_count": spiking_mesh_winner_count,
            "spiking_feature_norm_sum": round(spiking_feature_norm_sum, 6),
            "spiking_readout_update_norm_sum": round(spiking_readout_update_norm_sum, 6),
            "spiking_readout_applied_delta_norm_sum": round(
                spiking_readout_applied_delta_norm_sum, 6),
            "spiking_mesh_vector_encoder_update_norm_sum": round(
                spiking_mesh_vector_encoder_update_norm_sum, 6),
            "spiking_mesh_vector_encoder_applied_delta_norm_sum": round(
                spiking_mesh_vector_encoder_applied_delta_norm_sum, 6),
            "spiking_temporal_encoder_update_norm_sum": round(
                spiking_temporal_encoder_update_norm_sum, 6),
            "spiking_temporal_encoder_applied_delta_norm_sum": round(
                spiking_temporal_encoder_applied_delta_norm_sum, 6),
            "synaptic_mesh_update_norm_sum": round(synaptic_mesh_update_norm_sum, 6),
            "synaptic_mesh_da_phasic_mean": (
                mesh_da_phasic_sum / mesh_da_phasic_ticks if mesh_da_phasic_ticks else None),
            "synaptic_mesh_da_phasic_ticks": mesh_da_phasic_ticks,
            "synaptic_mesh_recurrent_nmda_gain_mean": (
                round(synaptic_mesh_recurrent_nmda_gain_weighted_sum
                      / synaptic_mesh_recurrent_nmda_gain_ticks, 6)
                if synaptic_mesh_recurrent_nmda_gain_ticks else None),
            "synaptic_mesh_recurrent_nmda_gain_ticks":
                synaptic_mesh_recurrent_nmda_gain_ticks,
            "synaptic_mesh_time_resolved_credit_tokens":
                spiking_mesh_time_resolved_credit_tokens,
            "synaptic_mesh_time_resolved_credit_ticks":
                spiking_mesh_time_resolved_credit_ticks,
            "ba44_connector_updates": ba44_updates,
            "ba44_context_tokens": ba44_context_tokens if learn_ba44 else None,
            "ba44_mean_learning_rate": (ba44_lr_sum / ba44_cos_count if ba44_cos_count else None),
            "onset_pairs_trained": len(onset_q_vecs),
            "hippocampal_episodes_trained": hippocampal_episodes,
            "hippocampal_episode_store_attempts": hippocampal_episode_store_attempts,
            "ba44_mean_post_update_cosine": (ba44_cos_sum / ba44_cos_count
                                               if ba44_cos_count else None),
            "ba44_learning": self.ba44_syntax_bridge.bridge_learning_telemetry(),
            "module_updates": {
                "dendritic_pairs": len(dend_batch_items),
                "spiking_tokens": self.spiking_language_loop.total_updates - updates_before,
                "ba44_connectors": ba44_updates,
                "onset_pairs": len(onset_q_vecs),
                "hippocampal_episodes": hippocampal_episodes,
            },
            **readout_stats,
            "readout_training_objective": ("shared shield-projected gradient with full-support bank; gain bound assumes fixed SWR/auxiliary contributions"
                                           if learn_dendritic else None),
            "bank_training_objective": ("full-vocabulary bounded-residual NLL with sparse update mask and atomic backtracking"
                                        if learn_dendritic else None),
            "throughput_tok_per_sec": round(wave_tokens / elapsed, 1),
            "mean_dopamine_DA": round(sum(da_levels) / float(max(1, len(da_levels))), 4),
            "mean_acetylcholine_ACh": round(sum(ach_levels) / float(max(1, len(ach_levels))), 4),
            "mean_plasticity_gate_f_mod": round(sum(f_mods) / float(max(1, len(f_mods))), 4),
            "mean_raw_chemistry_f_mod": round(sum(raw_f_mods) / float(max(1, len(raw_f_mods))), 6),
            "mean_applied_chemistry_f_mod": round(
                sum(f_mods) / (2.2 * max(1, len(f_mods))), 6),
            "min_dopamine_DA": round(min(da_levels), 4) if da_levels else None,
            "max_dopamine_DA": round(max(da_levels), 4) if da_levels else None,
            "min_plasticity_gate_f_mod": round(min(f_mods), 4) if f_mods else None,
            "max_plasticity_gate_f_mod": round(max(f_mods), 4) if f_mods else None,
            "f_mod_saturated_at_ceiling": bool(f_mods and min(f_mods) >= 2.19),
            "da_saturated_at_ceiling": bool(da_levels and min(da_levels) >= 1.99),
            # PC is retired from the unified token path; no PC-head loss is
            # computed by module-scoped mesh training.
            "pc_readout_loss_nats": None,
            "synaptic_trigrams_count": len(self.synaptic_trigram_g),
            "synaptic_fourgrams_count": len(self.synaptic_fourgram_g),
            "elapsed_sec": round(elapsed, 3),
        }

    def configure_online_learning(self, *, enabled: bool, passes: int = 1) -> None:
        """Explicitly control optional learning from statements in user chat.

        The policy is runtime-only and defaults to disabled after construction
        or checkpoint restore.  `online_learning_enabled` remains a second,
        legacy safety gate that can independently prohibit updates.
        """
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool")
        if isinstance(passes, bool) or not isinstance(passes, int) or not 1 <= passes <= 4:
            raise ValueError("passes must be an integer in [1, 4]")
        if int(getattr(self, "_evaluation_depth", 0)):
            raise RuntimeError("Cannot change online-learning policy during evaluation")
        self.external_online_learning_allowed = enabled
        self.external_online_learning_passes = passes

    def _online_dopamine_imprint_from_user(self, user_utterance: str) -> int:
        """Когда собеседник в диалоге сообщает новые сведения о себе (`I / my`) ИЛИ явно обучает модель новому
        причинно-следственному факту (`'Remember that ...'`, `'Note that ...'`, `'In <domain>, ...'`),
        холинергический/дофаминовый всплеск новизны (`ACh + DA burst`) консолидирует этот факт напрямую в
        синаптическую матрицу 8 192 дендритных NMDA-ветвей `DendriticPlateauMatrixReadout` и полюса `CA3`!"""
        if (not self.learning_enabled or not self.online_learning_enabled
                or not getattr(self, "external_online_learning_allowed", False)
                or int(getattr(self, "_evaluation_depth", 0))):
            return 0
        passes = int(getattr(self, "external_online_learning_passes", 1))
        if not 1 <= passes <= 4:
            raise ValueError("external_online_learning_passes must be in [1, 4]")
        p_strip = " .,!?;:'()[]{}" + chr(34)
        low_u = user_utterance.strip().lower()
        has_identity_fact = any(p in low_u for p in ("my name is", "i am building", "i'm building", "call me "))
        is_declarative_teaching = any(
            low_u.startswith(pref) for pref in ("remember that ", "note that ", "learn that ", "fact: ")
        )
        is_q = ("?" in user_utterance) or any(
            low_u.startswith(q) for q in ("what", "who", "how", "why", "where", "when", "remind", "do", "can", "explain")
        )
        if is_q or (not has_identity_fact and not is_declarative_teaching):
            return 0

        if is_declarative_teaching and not has_identity_fact:
            clean_fact = user_utterance.strip()
            for pref in ("Remember that ", "remember that ", "Note that ", "note that ", "Learn that ", "learn that ", "Fact: ", "fact: "):
                if clean_fact.startswith(pref):
                    clean_fact = clean_fact[len(pref) :].strip()
                    break
            if clean_fact and clean_fact[0].islower():
                clean_fact = clean_fact[0].upper() + clean_fact[1:]
            if clean_fact and clean_fact[-1] not in ".!?":
                clean_fact += "."
            s_ids = self.encode_text(clean_fact)
            r_ids = self.encode_text(clean_fact)
            if len(r_ids) < 4:
                return 0
            teach_pairs = [TokenizedDialogPair("online_declarative_teaching_da_burst", s_ids, r_ids, quality_reward_hint=2.8)]
            for _ in range(passes):
                self.train_wave_with_neuromodulator_reward(teach_pairs, wave_idx=1)
            return len(r_ids)

        first_sent = user_utterance.split(".")[0].strip() + "."
        inv_words: List[str] = []
        for w in first_sent.split():
            cl = w.strip(p_strip).lower()
            if cl in ("hi", "hello", "hey"):
                continue
            if cl in self.PRONOUN_INVERSION:
                rep = self.PRONOUN_INVERSION[cl]
                if len(inv_words) == 0 and w.strip(p_strip)[0].isupper():
                    rep = rep[0].upper() + rep[1:]
                suf = w[len(w.rstrip(p_strip)) :]
                inv_words.append(rep + suf)
            else:
                inv_words.append(w)

        inv_text = " ".join(inv_words)
        s_ids = self.encode_text(user_utterance)
        r_ids = self.encode_text(inv_text)
        if len(r_ids) < 4:
            return 0

        # Создаём временные пары для прокачки через синаптические матрицы с высоким дофамином (quality_reward_hint = 3.2)
        self.dialogue_state.register_user_identity(user_utterance, self.compute_stimulus_vec64(s_ids))
        cur_name = (self.dialogue_state.user_name or "user").strip()
        q_self = self.encode_text(f"Identity profile of {cur_name}: {user_utterance}")
        q_self_vec = self.compute_stimulus_vec64(q_self)
        self.dialogue_state.register_user_identity(user_utterance, q_self_vec)
        temp_pairs = [
            TokenizedDialogPair("online_user_da_burst", s_ids, r_ids, quality_reward_hint=3.2),
            TokenizedDialogPair("online_user_da_burst", q_self, r_ids, quality_reward_hint=3.2),
        ]
        for _ in range(passes):
            self.train_wave_with_neuromodulator_reward(temp_pairs, wave_idx=1)
        return len(r_ids)

    # ------------------------------------------------------------------
    # 100% ЧИСТЫЙ ПОСЛОВНЫЙ СИНТЕЗ ОТВЕТА ТОЛЬКО ИЗ СИНАПТИЧЕСКИХ ВЕСОВ + SON VTE
    # ------------------------------------------------------------------
    def _mark_fo_phrase_boundary(self, token_id: int) -> bool:
        """Route a generated sentence boundary to the branch-local FO relay."""
        token = self.decode_token(int(token_id)).strip().lower()
        is_boundary = token.endswith((".", "!", "?"))
        fo = getattr(getattr(self, "life", None), "fo", None)
        if is_boundary and fo is not None and callable(
                getattr(fo, "mark_phrase_boundary", None)):
            fo.mark_phrase_boundary()
        return is_boundary

    def _synthesize_single_beam_from_weights_only(
        self,
        q_vec: torch.Tensor,
        l5_vec: torch.Tensor,
        onset_pair: Tuple[int, int],
        temperature_jitter: float = 0.0,
        max_tokens: int = 36,
        use_ngrams: Optional[bool] = None,
        arcuate_pointer_map: Optional[Dict[int, Tuple[int, List[int]]]] = None,
    ) -> Tuple[List[int], float, str]:
        """Синтезирует одну траекторию ответа шаг за шагом:
          - Включает **Дугообразный Пучок (`Arcuate Fasciculus Synaptic Pointer`, Point 1)**:
            поддерживает раздельный внутренний след ролей коры (`role_state_ids` для `vp2, vp1, vc`) и моторный выход (`out_ids`).
            Когда дендритные плато возбуждают канонический ролевой токен из `arcuate_pointer_map`, в `out_ids` напрямую
            копируются BPE-токены сущности собеседника (`filler_tids`) без строкового `.replace()`!
          - Не-обученные anti-repeat и stranger-check барьеры отключены; выбор
            кандидатов остаётся за активными каналами и VTE."""
        require_quiescent_prediction_credit(self.spiking_language_loop, "language generation")
        ngrams_enabled = self.use_ngrams if use_ngrams is None else bool(use_ngrams)

        # Cortical activity and SON observations are refreshed for each emitted token.
        if not ngrams_enabled:
            role_state_ids: List[int] = []
            out_ids: List[int] = []
        else:
            role_state_ids = [onset_pair[0], onset_pair[1]]
            out_ids = [onset_pair[0], onset_pair[1]]

        total_syn_support = 0.0
        finish_reason = "token_budget"
        skip_canonical_subwords = 0

        start_pos = len(role_state_ids)
        for pos_i in range(start_pos, min(max_tokens, self.dendritic_plateau_readout.max_pos)):
            cur = role_state_ids[-1] if len(role_state_ids) >= 1 else None
            prev1 = role_state_ids[-2] if len(role_state_ids) >= 2 else cur
            prev2 = role_state_ids[-3] if len(role_state_ids) >= 3 else prev1

            cands: Dict[int, float] = {}

            # А. Матричное предсказание Нелинейного Дендритного Плато-Декодера (8,192 NMDA-ветви, Top-32 Sparse WTA, 0% N-грамм!)
            vp2 = q_vec if len(role_state_ids) < 3 else self.get_vec64(role_state_ids[-3])
            vp1 = q_vec if len(role_state_ids) < 2 else self.get_vec64(role_state_ids[-2])
            vc = q_vec if len(role_state_ids) < 1 else self.get_vec64(role_state_ids[-1])
            if not ngrams_enabled:
                token_ids, logits, token_moe, l5_vec = self._language_token_distribution(q_vec, role_state_ids, pos_i)
                if not self.spiking_language_loop.last_spike_nonzero:
                    # The mesh decoder has no decision when the recurrent
                    # population produced no event. A zero-logit vocabulary
                    # argmax would otherwise emit token ID 0 by accident.
                    finish_reason = "no_mesh_event"
                    break
                cands = dict(zip(token_ids, logits.tolist()))
            else:
                if bool(getattr(self, "ba44_syntax_enabled", True)):
                    syntax_context, syntax_state = self.ba44_syntax_bridge.snn_frame_context(
                        q_vec, role_state_ids, self.decode_token, self.get_vec64)
                    syntax_query = F.normalize(q_vec + float(getattr(self, "ba44_syntax_gain", 0.0))
                                               * syntax_context.to(q_vec), p=2, dim=0)
                else:
                    syntax_state = {"stack_depth": 0}
                    syntax_context = torch.zeros_like(q_vec)
                    syntax_query = q_vec
                traj = [self.get_vec64(t) for t in role_state_ids] if role_state_ids else [syntax_query]
                h_prev, s_emitted = self.dendritic_plateau_readout.wave_state(syntax_query, traj)
                dend_scores = self.dendritic_plateau_readout.predict_next_token_scores(vp2, vp1, vc, pos_i, syntax_query,
                                                                                       h_prev=h_prev, s_emitted=s_emitted)
                cortical_token_ids = list(dict.fromkeys(list(dend_scores) + self.spiking_language_loop.token_ids))
                token_input = self._transmit_temporal_vector(F.normalize(syntax_query + vc, p=2, dim=0))
                cortical_step = (
                    (lambda x: self.life.present(
                        self, x, concepts=self._language_concept_labels(role_state_ids)))
                    if int(syntax_state.get("stack_depth", 0)) > 0
                    else self._single_tick_cortical_step)
                with without_prediction_credit(self.spiking_language_loop):
                    cortical_scores, token_moe = self.spiking_language_loop.step(
                        token_input, cortical_token_ids, learn=False, cortical_step=cortical_step)
                cands = dict(zip(cortical_token_ids, cortical_scores.tolist()))
                for cid, d_sc in dend_scores.items():
                    cands[cid] = cands.get(cid, 0.0) + 0.45 * d_sc
                l5_vec = F.normalize(F.adaptive_avg_pool1d(token_moe.combined_l5_drive.mean(0).view(1, 1, -1), 64).flatten(), dim=0)
            self.last_cortical_trajectory_trace = getattr(self, "last_cortical_trajectory_trace", [])
            self.last_cortical_trajectory_trace.append(list(token_moe.active_expert_names))
            col_rates = self._son_firing_rates_from_output(token_moe)
            col_som_err = self._son_prediction_errors_from_output(token_moe).to(col_rates.device)
            col_api_err = torch.tensor([float(c.dendrite.last_apical_fep_error) for c in self.moe_cortex.columns])
            col_gates = token_moe.gating_weights

            # Б. Если режим N-грамм ВКЛЮЧЁН (ON), добавляем проводимости 4-грамм, 3-грамм и 2-грамм
            if ngrams_enabled and cur is not None and prev1 is not None and prev2 is not None:
                if (prev2, prev1, cur) in self.synaptic_fourgram_g:
                    for nxt, g4 in self.synaptic_fourgram_g[(prev2, prev1, cur)].items():
                        ctx_v = self.synaptic_trigram_ctx.get((prev1, cur, nxt))
                        cos_q = float(torch.dot(syntax_query, ctx_v).item()) if ctx_v is not None else 0.5
                        cands[nxt] = cands.get(nxt, 0.0) + g4 * (1.5 + 3.2 * max(0.0, cos_q))

                if (prev1, cur) in self.synaptic_trigram_g:
                    for nxt, g3 in self.synaptic_trigram_g[(prev1, cur)].items():
                        ctx_v = self.synaptic_trigram_ctx.get((prev1, cur, nxt))
                        cos_q = float(torch.dot(syntax_query, ctx_v).item()) if ctx_v is not None else 0.3
                        cands[nxt] = cands.get(nxt, 0.0) + g3 * (1.0 + 2.8 * max(0.0, cos_q))

                if len(cands) < 4 and cur in self.synaptic_bigram_g:
                    for nxt, g2 in self.synaptic_bigram_g[cur].items():
                        cands[nxt] = cands.get(nxt, 0.0) + 0.45 * g2

            if not cands:
                finish_reason = "empty_distribution"
                break

            # В. Вклад матрицы PredictiveCodingCorticalReadout W_readout [256, 50257]
            if ngrams_enabled and cur is not None and prev1 is not None and prev2 is not None:
                top_cand_ids = [cid for cid, _ in sorted(cands.items(), key=lambda kv: kv[1], reverse=True)[:48]]
                pc_scores = self._materialize_pc_readout().score_candidates(
                    prev2_id=prev2,
                    prev1_id=prev1,
                    cur_id=cur,
                    topic_vec64=syntax_query,
                    l5_vec64=l5_vec,
                    candidate_ids=top_cand_ids,
                )
                for cid, pc_s in pc_scores.items():
                    cands[cid] = cands.get(cid, 0.0) + 2.2 * pc_s

            if ngrams_enabled and bool(getattr(self, "ba44_syntax_enabled", True)):
                syntax_ids = list(cands)
                syntax_logits = torch.tensor([cands[token_id] for token_id in syntax_ids],
                                             dtype=torch.float32)
                syntax_logits, syntax_report = self.ba44_syntax_bridge.modulate_snn_candidates(
                    q_vec, role_state_ids, syntax_ids, syntax_logits,
                    self.decode_token, self.get_vec64, spiking_logits=cortical_scores,
                    frame_state=syntax_state, active_context=syntax_context)
                cands.update({int(token_id): float(score) for token_id, score in
                              zip(syntax_ids, syntax_logits.tolist())})
                self.last_ba44_syntax_report = {
                    "enabled": True,
                    "status": ("applied" if syntax_report.get("candidate_bias_applied", False)
                               else "context_only"),
                    "position": int(pos_i), **syntax_report}
                trace = getattr(self, "last_ba44_syntax_trace", None)
                if trace is not None:
                    trace.append(dict(self.last_ba44_syntax_report))
                    if len(trace) > 512:
                        del trace[:-512]

            # Оставляем только заданную температуру; эвристические anti-repeat
            # маски и штрафы сняты из генерационного контура.
            if temperature_jitter > 0.0:
                for cid in list(cands.keys()):
                    cands[cid] += self._ensure_local_python_rng().gauss(
                        0.0, temperature_jitter)

            sorted_cands = sorted(cands.items(), key=lambda kv: kv[1], reverse=True)
            best_nxt, best_score = sorted_cands[0]
            if best_nxt == self.eos_token_id:
                finish_reason = "learned_eos"
                break
            role_state_ids.append(best_nxt)

            # Г3. Аксональная инъекция Дугообразного Пучка (Arcuate Fasciculus Token-ID Pointer, Point 1):
            if skip_canonical_subwords > 0:
                skip_canonical_subwords -= 1
            elif arcuate_pointer_map and int(best_nxt) in arcuate_pointer_map:
                span_len, filler_tids = arcuate_pointer_map[int(best_nxt)]
                out_ids.extend(filler_tids)
                skip_canonical_subwords = max(0, int(span_len) - 1)
                self.last_arcuate_token_injections = getattr(self, "last_arcuate_token_injections", 0) + 1
            else:
                out_ids.append(best_nxt)

            total_syn_support += max(0.1, min(3.0, best_score * 0.1))
            # Д. Рефлексивное наблюдение 17-й колонки SON и проверка естественного стоп-крана SON_MOTOR_STOP
            is_end_punct = self._mark_fo_phrase_boundary(best_nxt)
            # The verdict's side effects (recurrent context) are kept; its motor
            # stop signal is intentionally not a termination criterion here.
            self.son_column.observe_and_reflect_step(
                col_firing_rates=col_rates,
                col_somatic_errors=col_som_err,
                col_apical_errors=col_api_err,
                col_gating_weights=col_gates,
                candidate_token_vec64=self.get_vec64(best_nxt),
                is_sentence_boundary_punct=is_end_punct,
                tokens_generated_so_far=len(role_state_ids),
                syntax_transition_support=1.0 if len(role_state_ids) < 16 else 0.15,
                domain_conflict_energy=0.0,
                learn=False,
            )
            # Phrase-boundary reflection may update recurrent context, but
            # surface punctuation and SON motor heuristics do not terminate
            # language generation. The decoder's learned EOS is the stop.

        mean_sup = total_syn_support / float(max(1, len(out_ids)))
        return out_ids, mean_sup, finish_reason

    def _synthesize_neural_beam_search(
        self,
        q_vec: torch.Tensor,
        l5_vec: torch.Tensor,
        onset_pair: Tuple[int, int] = (0, 0),
        max_tokens: int = 36,
        arcuate_pointer_map: Optional[Dict[int, Tuple[int, List[int]]]] = None,
        beam_width: int = 3,
        branch_factor: int = 3,
        initial_role_state_ids: Optional[List[int]] = None,
        mesh_recovery_extra_windows: int = 0,
    ) -> List[Dict[str, object]]:
        require_quiescent_prediction_credit(self.spiking_language_loop, "language beam generation")
        beam_width = max(1, int(beam_width))
        branch_factor = max(1, int(branch_factor))
        if (isinstance(mesh_recovery_extra_windows, bool)
                or not isinstance(mesh_recovery_extra_windows, int)
                or not 0 <= mesh_recovery_extra_windows <= 16):
            raise ValueError("mesh_recovery_extra_windows must be an integer in [0, 16]")
        position_offset = len(initial_role_state_ids or [])
        # A single causal trajectory has no siblings to restore. Keep the
        # original rollback snapshot and export only the terminal trajectory.
        single_path = beam_width == 1 and branch_factor == 1
        initial_state = self.export_language_dynamic_state(include_synapse_matrices=False)
        initial = {
            "role_state_ids": list(initial_role_state_ids or []), "out_ids": [],
            "skip_canonical_subwords": 0, "log_probability": 0.0,
            "decision_count": 0, "non_eos_decision_count": 0,
            "total_syn_support": 0.0, "non_eos_syn_support": 0.0,
            "normalized_score": 0.0, "stopped_by_son": False,
            "stopped_by_learned_eos": False,
            "finished": False, "terminal": False, "completion_success": False,
            "eos_selected": False, "finish_reason": "active", "last_son_free_energy": 0.0,
            "evidence_trace": copy.deepcopy(getattr(self, "last_token_evidence_trace", [])),
            "dynamic_state": initial_state,
        }
        active: List[Dict[str, object]] = [initial]
        completed: List[Dict[str, object]] = []

        def normalized_score(beam: Dict[str, object]) -> float:
            # The numerator contains only continuation decisions, so its length
            # penalty must not include tokens that predate a continuation.
            length = max(1, int(beam.get("decision_count", 0)))
            return float(beam["log_probability"]) / float(length ** 0.7)

        def rank_beams(beams: List[Dict[str, object]]) -> List[Dict[str, object]]:
            return sorted(beams, key=lambda beam: (
                -float(beam["normalized_score"]),
                -float(beam["log_probability"]),
                tuple(beam["out_ids"]),
            ))

        def append_decision_record(
            beam: Dict[str, object], ledger: Dict[str, object], *,
            selected_token_id: Optional[int], branch_token_ids: List[int],
            status: str, surface_token_ids: Optional[List[int]] = None,
        ) -> List[Dict[str, object]]:
            records = list(beam.get("evidence_trace", []))
            records.append(self._token_decision_record(
                ledger, selected_token_id=selected_token_id,
                branch_token_ids=branch_token_ids, status=status,
                surface_token_ids=surface_token_ids))
            return records[-512:]

        try:
            token_limit = min(
                int(max_tokens),
                max(0, self.dendritic_plateau_readout.max_pos - position_offset),
            )
            for local_pos in range(token_limit):
                pos_i = position_offset + local_pos
                children: Dict[Tuple[int, ...], Dict[str, object]] = {}
                for parent in active:
                    if not single_path:
                        self.load_language_branch_state(parent["dynamic_state"])
                    role_state_ids = list(parent["role_state_ids"])
                    token_ids, logits, token_moe, l5_vec = self._language_token_distribution(
                        q_vec, role_state_ids, pos_i,
                        **({"mesh_recovery_extra_windows": mesh_recovery_extra_windows}
                           if mesh_recovery_extra_windows else {}))
                    trace_rows = getattr(self, "last_token_evidence_trace", [])
                    if (isinstance(trace_rows, list) and trace_rows
                            and isinstance(trace_rows[-1], dict)
                            and int(trace_rows[-1].get("position", pos_i)) == pos_i):
                        current_ledger = copy.deepcopy(trace_rows[-1])
                    else:
                        current_ledger = {
                            "position": int(pos_i), "prefix": list(role_state_ids),
                            "stage": "mesh_decoder", "mesh_event_available": bool(
                                getattr(self.spiking_language_loop, "last_spike_nonzero", False)),
                        }
                    self.last_cortical_trajectory_trace = getattr(self, "last_cortical_trajectory_trace", [])
                    self.last_cortical_trajectory_trace.append(list(token_moe.active_expert_names))
                    col_rates = self._son_firing_rates_from_output(token_moe)
                    col_som_err = self._son_prediction_errors_from_output(token_moe).to(col_rates.device)
                    col_api_err = torch.tensor([
                        float(c.dendrite.last_apical_fep_error) for c in self.moe_cortex.columns
                    ])
                    if not token_ids or not logits.numel():
                        status = str(current_ledger.get("decision_status", "empty_distribution"))
                        reason = (status if status in {"invalid_logits_shape", "non_finite_logits"}
                                  else "empty_distribution")
                        parent["evidence_trace"] = append_decision_record(
                            parent, current_ledger, selected_token_id=None,
                            branch_token_ids=role_state_ids, status=reason)
                        parent["dynamic_state"] = self.export_language_dynamic_state(
                            include_synapse_matrices=False, include_evidence_trace=False)
                        parent["finished"] = True
                        parent["terminal"] = True
                        parent["completion_success"] = False
                        parent["eos_selected"] = False
                        parent["finish_reason"] = reason
                        completed.append(parent)
                        continue
                    mesh_event_available = bool(
                        current_ledger.get(
                            "mesh_event_available", self.spiking_language_loop.last_spike_nonzero))
                    if not mesh_event_available:
                        parent["evidence_trace"] = append_decision_record(
                            parent, current_ledger, selected_token_id=None,
                            branch_token_ids=role_state_ids, status="no_mesh_event")
                        parent["dynamic_state"] = self.export_language_dynamic_state(
                            include_synapse_matrices=False, include_evidence_trace=False)
                        parent["finished"] = True
                        parent["terminal"] = True
                        parent["completion_success"] = False
                        parent["eos_selected"] = False
                        parent["finish_reason"] = "no_mesh_event"
                        completed.append(parent)
                        continue

                    log_probabilities = logits.log_softmax(0)
                    controlled = logits.clone()
                    top_count = min(branch_factor, int(controlled.numel()))
                    order = _native_ranked_indices(controlled, top_count)
                    if not order:
                        parent["evidence_trace"] = append_decision_record(
                            parent, current_ledger, selected_token_id=None,
                            branch_token_ids=role_state_ids, status="empty_distribution")
                        parent["dynamic_state"] = self.export_language_dynamic_state(
                            include_synapse_matrices=False, include_evidence_trace=False)
                        parent["finished"] = True
                        parent["terminal"] = True
                        parent["completion_success"] = False
                        parent["eos_selected"] = False
                        parent["finish_reason"] = "empty_distribution"
                        completed.append(parent)
                        continue

                    best_idx = order[0]
                    best_nxt = int(token_ids[best_idx])
                    best_score = float(controlled[best_idx])
                    post_distribution_state = (None if single_path else
                        self.export_language_dynamic_state(
                            include_synapse_matrices=False, include_evidence_trace=False))
                    expanded = False
                    for token_idx in order[:branch_factor]:
                        # The current live state is already the post-distribution
                        # state for the first viable child. Restore it only before
                        # sibling children, after the previous candidate's SON and
                        # arcuate updates have run.
                        if expanded:
                            self.load_language_dynamic_state(post_distribution_state)
                        expanded = True
                        best_nxt = int(token_ids[token_idx])
                        best_score = float(controlled[token_idx])
                        next_role_ids = role_state_ids + [best_nxt]
                        next_out_ids = list(parent["out_ids"])
                        skip_canonical = int(parent["skip_canonical_subwords"])
                        arc_injections = 0
                        is_eos = best_nxt == self.eos_token_id
                        previous_surface_count = len(parent["out_ids"])
                        if not is_eos:
                            if skip_canonical > 0:
                                skip_canonical -= 1
                            elif arcuate_pointer_map and best_nxt in arcuate_pointer_map:
                                span_len, filler_tids = arcuate_pointer_map[best_nxt]
                                next_out_ids.extend(filler_tids)
                                skip_canonical = max(0, int(span_len) - 1)
                                arc_injections = 1
                                self.last_arcuate_token_injections = getattr(
                                    self, "last_arcuate_token_injections", 0) + 1
                            else:
                                next_out_ids.append(best_nxt)

                        son_free_energy = float(parent["last_son_free_energy"])
                        if not is_eos:
                            is_end_punct = self._mark_fo_phrase_boundary(best_nxt)
                            verdict = self.son_column.observe_and_reflect_step(
                                col_firing_rates=col_rates,
                                col_somatic_errors=col_som_err,
                                col_apical_errors=col_api_err,
                                col_gating_weights=token_moe.gating_weights,
                                candidate_token_vec64=self.get_vec64(best_nxt),
                                is_sentence_boundary_punct=is_end_punct,
                                tokens_generated_so_far=len(next_role_ids),
                                syntax_transition_support=1.0 if len(next_role_ids) < 16 else 0.15,
                                domain_conflict_energy=0.0,
                                learn=False,
                            )
                            son_free_energy = float(verdict.son_free_energy_F)
                        # SON observes the emitted surface and feeds its
                        # recurrent state, but it does not veto/stop output.
                        # Only a learned EOS ends this branch.
                        stopped = is_eos
                        finish_reason = "learned_eos" if is_eos else "active"
                        decision_count = int(parent.get("decision_count", 0)) + 1
                        support = max(0.1, min(3.0, best_score * 0.1))
                        non_eos_count = int(parent.get("non_eos_decision_count", 0)) + int(not is_eos)
                        non_eos_support = float(parent.get("non_eos_syn_support", 0.0))
                        if not is_eos:
                            non_eos_support += support
                        child_evidence_trace = append_decision_record(
                            parent, current_ledger, selected_token_id=best_nxt,
                            branch_token_ids=next_role_ids, status="selected_by_search",
                            surface_token_ids=next_out_ids[previous_surface_count:])
                        child = {
                            "role_state_ids": next_role_ids,
                            "out_ids": next_out_ids,
                            "skip_canonical_subwords": skip_canonical,
                            "log_probability": float(parent["log_probability"]) + float(log_probabilities[token_idx]),
                            "decision_count": decision_count,
                            "non_eos_decision_count": non_eos_count,
                            "total_syn_support": float(parent["total_syn_support"]) + support,
                            "non_eos_syn_support": non_eos_support,
                            "stopped_by_son": False,
                            "stopped_by_learned_eos": is_eos,
                            "finished": stopped,
                            "terminal": stopped,
                            "completion_success": is_eos,
                            "eos_selected": is_eos,
                            "finish_reason": finish_reason,
                            "last_son_free_energy": son_free_energy,
                            "evidence_trace": child_evidence_trace,
                            "arcuate_injections": int(parent.get("arcuate_injections", 0)) + arc_injections,
                            "dynamic_state": (None if single_path else
                                              self.fork_language_branch_state(post_distribution_state)),
                        }
                        child["normalized_score"] = normalized_score(child)
                        key = tuple(next_role_ids)
                        previous = children.get(key)
                        if previous is None or float(child["normalized_score"]) > float(previous["normalized_score"]):
                            children[key] = child
                    if not expanded:
                        parent["dynamic_state"] = post_distribution_state
                        parent["evidence_trace"] = append_decision_record(
                            parent, current_ledger, selected_token_id=None,
                            branch_token_ids=role_state_ids, status="empty_distribution")
                        parent["finished"] = True
                        parent["terminal"] = True
                        parent["completion_success"] = False
                        parent["eos_selected"] = False
                        parent["finish_reason"] = "empty_distribution"
                        completed.append(parent)

                next_active = []
                for child in children.values():
                    if bool(child["finished"]):
                        completed.append(child)
                    else:
                        next_active.append(child)
                active = rank_beams(next_active)[:beam_width]
                completed = rank_beams(completed)[:beam_width * 2]
                if not active:
                    break

            for beam in active:
                if beam["finish_reason"] == "active":
                    beam["finish_reason"] = "token_budget"
                beam["finished"] = True
                beam["terminal"] = True
            # Completion is not an implicit ranking bonus. EOS and budget-ended
            # paths compete under the same continuation log-probability score.
            results = rank_beams(completed + active)[:beam_width]
            if not results:
                results = [initial]
            for beam in results:
                if single_path and beam["dynamic_state"] is None:
                    beam["dynamic_state"] = self.export_language_dynamic_state(
                        include_synapse_matrices=False, include_evidence_trace=False)
                beam["normalized_score"] = normalized_score(beam)
                decisions = max(1, int(beam.get("decision_count", 0)))
                non_eos_decisions = max(1, int(beam.get("non_eos_decision_count", 0)))
                beam["mean_syn_support"] = float(beam["total_syn_support"]) / float(decisions)
                beam["mean_non_eos_syn_support"] = (
                    float(beam.get("non_eos_syn_support", 0.0)) / float(non_eos_decisions))
            return results
        finally:
            self.load_language_dynamic_state(initial_state)

    def clause_content_ids(self, token_ids):
        """One address convention for CA3 cue imprinting and clause retrieval."""
        selected = []
        for token_id in token_ids:
            piece = self.decode_token(token_id).strip(" .,!?;:'()[]{}" + chr(34))
            if len(piece) >= 3 and piece.lower() not in self.CONTENT_STOP:
                selected.append(token_id)
        return selected

    def ca3_sdr_address(self, text, bpe_ids):
        """Recover word identity when no complete BPE fragment survived.

        This convention affects only an explicitly reindexed CA3 bank.
        Dense VSA cues, actual token IDs and decoder weights are unchanged.
        """
        if (getattr(self, "ca3_fragment_address", False)
                and not self.clause_content_ids(bpe_ids)):
            from ziwago.cognition.language.word_address import word_addresses
            return word_addresses(text) or bpe_ids
        return bpe_ids

    def compute_clause_attractor_poles(
        self,
        user_utterance: str,
        enable_multi_hop: bool = False,
        role_filler_bindings: Optional[Dict[str, str]] = None,
    ) -> List[torch.Tensor]:
        """Разбивает длинный незнакомый стимул на смысловые клаузы (по знакам `,`, `;`, `—`, `--`, `while`, `before`, `after`, `and`),
        выполняет каноническую ролевую проекцию `ThetaGammaRoleFillerBinder`, отсекает дискурсивные вводные конструкции
        (`'Remind me,'`, `'Tell me,'`) и проецирует каждую клаузу на ближайший релевантный полюс `W_CA3`.
        При `enable_multi_hop = True` (или запросе причинной цепочки) выполняет 2-хоповый транзитивный вывод ($A \\implies B \\implies C$)."""
        self.last_multi_hop_used = False
        self.last_ca3_top1_resonance = 1.0
        self.last_identity_profile_used = False
        self.last_consolidated_schema_boost_used = False
        self.last_selected_ca3_pole_indices: List[int] = []
        self.last_selected_ca3_pole_saliences: List[float] = []
        self.last_selected_ca3_pole_resonances: List[float] = []

        # 0. Каноническая проекция переменных слотов Role x Filler (например, hollandaise -> mayonnaise для поиска схемы в CA3):
        slot_bindings = (self.role_filler_binder.extract_slot_bindings(user_utterance)
                         if role_filler_bindings is None else role_filler_bindings)
        canonical_utt = self.role_filler_binder.rewrite_utterance_to_canonical_for_ca3(user_utterance, slot_bindings)

        # 1. Явная маршрутизация рабочей памяти самоидентификации (ziwago_v12_conversational_mind.py):
        domains = self.dialogue_state.classify_utterance_domains(canonical_utt)
        if (
            self.dialogue_state.is_identity_query(canonical_utt)
            and self.dialogue_state.identity_pole_vec is not None
            and domains == ["self_identity"]
        ):
            self.last_ca3_top1_resonance = 2.5
            self.last_identity_profile_used = True
            self._record_pole_telemetry_from_vectors([self.dialogue_state.identity_pole_vec], [2.5])
            return [self.dialogue_state.identity_pole_vec]

        # 2. Очистка вводных дискурсивных оборотов перед клаузальным разбиением (чтобы 'Remind me,' не порождала ложный полюс!):
        cleaned_utt = canonical_utt.strip()
        lower_utt = cleaned_utt.lower()
        discourse_prefixes = (
            "remind me,",
            "tell me,",
            "by the way,",
            "excuse me,",
            "step by step,",
            "in detail,",
            "explain in detail,",
            "hi, how are you doing?",
            "hi!",
            "hello,",
        )
        for pref in discourse_prefixes:
            if lower_utt.startswith(pref):
                rest = cleaned_utt[len(pref) :].strip()
                if len(rest.split()) >= 3:
                    cleaned_utt = rest
                    break

        raw_clauses = [
            c.strip()
            for c in cleaned_utt.replace("—", "|")
            .replace("--", "|")
            .replace(";", "|")
            .replace(",", "|")
            .replace(" while ", "|")
            .replace(" before ", "|")
            .replace(" after ", "|")
            .replace(" and ", "|")
            .split("|")
            if len(c.strip().split()) >= 2
        ]
        if not raw_clauses:
            raw_clauses = [cleaned_utt]

        stop_words = self.CONTENT_STOP
        p_strip = " .,!?;:'()[]{}" + chr(34)

        # ТЕТА-ФАЗОВАЯ ПРЕЦЕССИЯ О'КИФА-ЛИСМАНА (BA46 Theta-Phase Temporal Queue):
        clause_candidates: List[Tuple[int, float, torch.Tensor]] = []
        max_resonance_seen = 0.0
        for tau_phase, cl in enumerate(raw_clauses):
            if self.dialogue_state.is_identity_query(cl) and self.dialogue_state.identity_pole_vec is not None:
                self.last_identity_profile_used = True
                clause_candidates.append((tau_phase, 2.5, self.dialogue_state.identity_pole_vec))
                max_resonance_seen = max(max_resonance_seen, 2.5)
                continue
            cl_ids = self.encode_text(cl)
            content_ids = self.clause_content_ids(cl_ids)
            if not content_ids:
                continue
            cl_vec = self.compute_stimulus_vec64(content_ids)
            cl_sdr = self.dendritic_plateau_readout._compute_cortical_sdr2048(content_ids, normalize=False)
            pole_vec, poles_info = self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(
                cl_vec,
                q_sdr2048=cl_sdr,
                recent_poles=self.dialogue_state.recent_pole_vectors,
            )
            if getattr(self.dendritic_plateau_readout, "last_consolidated_boost_applied", False):
                self.last_consolidated_schema_boost_used = True
            if poles_info:
                max_resonance_seen = max(max_resonance_seen, float(poles_info[0][0]))
            if not poles_info or poles_info[0][0] < 0.25:
                continue
            clause_candidates.append((tau_phase, poles_info[0][0], pole_vec))

        # Отбираем уникальные полюса с самым высоким резонансом CA3, но возвращаем их в ХРОНОЛОГИЧЕСКОМ порядке фаз tau_phase!
        clause_candidates.sort(key=lambda item: item[1], reverse=True)
        chosen_with_phase: List[Tuple[int, float, torch.Tensor]] = []
        for tau_p, sc, p_vec in clause_candidates:
            if not any(float(torch.dot(p_vec, ex).item()) > 0.88 for _, _, ex in chosen_with_phase):
                chosen_with_phase.append((tau_p, sc, p_vec))
            if len(chosen_with_phase) >= 2:
                break
        chosen_with_phase.sort(key=lambda item: item[0])
        selected_poles: List[torch.Tensor] = [p_vec for _, _, p_vec in chosen_with_phase]
        selected_res: List[float] = [round(float(sc), 4) for _, sc, _ in chosen_with_phase]

        if len(selected_poles) < 2 and len(domains) >= 2:
            all_content_ids = self.clause_content_ids(self.encode_text(cleaned_utt))
            sub_poles: List[Tuple[int, float, torch.Tensor]] = []
            for w_start in range(0, max(1, len(all_content_ids) - 2), 2):
                sub_ids = all_content_ids[w_start : w_start + 4]
                if len(sub_ids) >= 2:
                    sv = self.compute_stimulus_vec64(sub_ids)
                    ssdr = self.dendritic_plateau_readout._compute_cortical_sdr2048(sub_ids, normalize=False)
                    pv, p_info = self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(
                        sv,
                        q_sdr2048=ssdr,
                        recent_poles=self.dialogue_state.recent_pole_vectors,
                    )
                    if getattr(self.dendritic_plateau_readout, "last_consolidated_boost_applied", False):
                        self.last_consolidated_schema_boost_used = True
                    if p_info:
                        max_resonance_seen = max(max_resonance_seen, float(p_info[0][0]))
                    if p_info and p_info[0][0] >= 0.28:
                        sub_poles.append((w_start, p_info[0][0], pv))
            sub_poles.sort(key=lambda kv: kv[1], reverse=True)
            for w_pos, sc, p_vec in sub_poles:
                if not any(float(torch.dot(p_vec, ex).item()) > 0.88 for ex in selected_poles):
                    selected_poles.append(p_vec)
                    selected_res.append(round(float(sc), 4))
                if len(selected_poles) >= 2:
                    break

        first_hop_was_ca3_admitted = bool(selected_poles)
        if not selected_poles:
            if self.dialogue_state.identity_pole_vec is not None and self.dialogue_state.is_identity_query(canonical_utt):
                self.last_identity_profile_used = True
                selected_poles.append(self.dialogue_state.identity_pole_vec)
                selected_res.append(2.5)
                max_resonance_seen = 2.5
            else:
                u_ids = self.encode_text(cleaned_utt)
                c_ids = [
                    tid for tid in u_ids
                    if len(self.decode_token(tid).strip(p_strip)) >= 4
                    and self.decode_token(tid).strip(p_strip).lower() not in stop_words
                ] or u_ids
                p_fallback, fb_info = self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(
                    self.compute_stimulus_vec64(c_ids),
                    q_sdr2048=self.dendritic_plateau_readout._compute_cortical_sdr2048(
                        self.ca3_sdr_address(cleaned_utt, c_ids), normalize=False),
                    recent_poles=self.dialogue_state.recent_pole_vectors,
                )
                if getattr(self.dendritic_plateau_readout, "last_consolidated_boost_applied", False):
                    self.last_consolidated_schema_boost_used = True
                fb_sc = float(fb_info[0][0]) if fb_info else 0.0
                max_resonance_seen = max(max_resonance_seen, fb_sc)
                selected_poles.append(p_fallback)
                selected_res.append(round(fb_sc, 4))

        self.last_ca3_top1_resonance = round(max_resonance_seen, 4)

        # 3. МНОГОШАГОВЫЙ ТРАНЗИТИВНЫЙ ВЫВОД В CA3 (Multi-Hop Cortical Rollout, A => B => C):
        multi_hop_triggers = ("step by step", "causal chain", "consequently", "how does that lead to", "trace the chain")
        wants_multi_hop = enable_multi_hop or any(t in lower_utt for t in multi_hop_triggers)
        if wants_multi_hop and first_hop_was_ca3_admitted and len(selected_poles) == 1:
            u_ids_all = self.encode_text(cleaned_utt)
            s_sdr0 = self.dendritic_plateau_readout._compute_cortical_sdr2048(u_ids_all, normalize=False)
            hop2 = self.dendritic_plateau_readout.discover_second_hop_ca3_pole(
                first_pole_vec=selected_poles[0],
                stimulus_sdr2048=s_sdr0,
                recent_poles=self.dialogue_state.recent_pole_vectors,
            )
            if hop2 is not None:
                selected_poles.append(hop2[1])
                selected_res.append(round(float(hop2[0]), 4))
                self.last_multi_hop_used = True

        self._record_pole_telemetry_from_vectors(selected_poles, selected_res)
        return selected_poles

    def _record_pole_telemetry_from_vectors(
        self,
        pole_vecs: List[torch.Tensor],
        resonances: List[float],
    ) -> None:
        """Записывает точные индексы и значимости выбранных полюсов `w_ca3_attractors` для проверяемого паспорта ответа."""
        self.last_selected_ca3_pole_indices = []
        self.last_selected_ca3_pole_saliences = []
        self.last_selected_ca3_pole_resonances = list(resonances)
        attr = self.dendritic_plateau_readout.w_ca3_attractors
        sal = self.dendritic_plateau_readout.w_ca3_salience
        if attr.shape[0] == 0:
            return
        with torch.no_grad():
            for pv in pole_vecs:
                p_norm = F.normalize(pv, p=2, dim=0)
                similarities = attr @ p_norm
                idx = int(torch.argmax(similarities).item())
                if float(similarities[idx].item()) < 0.9999:
                    self.last_selected_ca3_pole_indices.append(-1)
                    self.last_selected_ca3_pole_saliences.append(1.0)
                    continue
                self.last_selected_ca3_pole_indices.append(idx)
                s_val = float(sal[idx].item()) if sal.shape[0] > idx else 1.0
                self.last_selected_ca3_pole_saliences.append(round(s_val, 4))

    def evaluate_semantic_pole_closure_and_grounding(
        self,
        question_text: str,
        response_text: str,
        pole_salience: float = 1.0,
    ) -> Dict[str, object]:
        """Предохранители A1 (Финальный санитайзер генерации) и A2 (Семантический критерий отбора полюсов >= 0.80):
        Заменяет поверхностный `grammar_coherent` строгой семантической проверкой:
          1) Синтаксическая и пунктуационная чистота (`evaluate_grammar_and_artifacts`);
          2) Запрет утечки чужой идентичности из тренировочного корпуса (`Alex` без представления в текущей сессии);
          3) Двунаправленное семантическое замыкание `semantic_closure_score >= 0.80` (пересечение концептуальных основ
             `q_stems & r_stems`, совпадение канонического домена схемы при `salience >= 4.50` или подтверждённая
             самоидентификация пользователя)."""
        grammar_ok = bool(evaluate_grammar_and_artifacts(response_text)["grammar_coherent"])
        verifier = getattr(self, "external_grounding_verifier_fn", None)
        try:
            evidence = (verifier(question_text, response_text) if callable(verifier)
                        else self._strict_content_polarity_verifier(question_text, response_text))
            if not isinstance(evidence, dict):
                raise ValueError("Grounding verifier must return a dictionary")
            verified = bool(evidence.get("grounded", evidence.get("verified", False)))
            score = float(evidence.get("semantic_closure_score", evidence.get("score", 1.0 if verified else 0.0)))
            if not math.isfinite(score):
                raise ValueError("Nonfinite grounding score")
        except Exception as exc:
            evidence = {"grounded": False, "reason": f"verifier_failed:{type(exc).__name__}"}
            verified, score = False, 0.0
        return {
            "grounded": bool(grammar_ok and verified and score >= 0.80),
            "semantic_closure_score": round(min(1.0, max(0.0, score)) if grammar_ok else 0.0, 4),
            "grammar_coherent": grammar_ok,
            "reason": str(evidence.get("reason", "external_verifier")) if grammar_ok else "grammar_incoherent",
            "grounding_verifier_result": evidence,
        }

    @staticmethod
    def _strict_content_polarity_verifier(prompt: str, response: str) -> Dict[str, object]:
        """Conservative lexical fallback, not an assertion of world truth.

        Domain membership and pole strength are never factual evidence. Hosts can
        replace this fallback with a source-backed external verifier.
        """
        stop = {"what", "how", "why", "where", "when", "who", "does", "do", "is", "are", "was", "were",
                "the", "a", "an", "in", "of", "to", "with", "can", "you", "your", "my", "his", "her",
                "and", "or", "for", "from", "that", "this", "have", "has", "explain", "please", "tell",
                "me", "about", "know", "as", "i", "it", "we", "our"}
        q_words = set(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", prompt.lower()))
        r_words = set(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", response.lower()))
        negatives = {"not", "never", "no", "cannot", "can't", "isn't", "doesn't", "without"}
        positive = {"increase", "increases", "activate", "activates", "promote", "promotes", "enable", "enables"}
        negative = {"decrease", "decreases", "inhibit", "inhibits", "suppress", "suppresses", "prevent", "prevents"}
        polarity_ok = bool(q_words & negatives) == bool(r_words & negatives)
        polarity_ok = polarity_ok and not ((q_words & positive and r_words & negative)
                                            or (q_words & negative and r_words & positive))
        q_content = q_words - stop - negatives
        r_content = r_words - stop - negatives
        overlap = len(q_content & r_content)
        coverage = overlap / max(1, len(q_content))
        grounded = bool(polarity_ok and overlap >= min(2, len(q_content)) and q_content and coverage >= 0.80)
        return {"grounded": grounded, "semantic_closure_score": coverage if grounded else 0.0,
                "reason": "strict_content_polarity_overlap" if grounded else "content_or_polarity_mismatch",
                "polarity_match": polarity_ok, "content_overlap": overlap}

    def execute_sws_ca3_apoptotic_pole_sanitization(self) -> Dict[str, int]:
        """Предохранитель A2 + A4 (Vectorized SWS Apoptotic Pole Sanitization):
        Векторизованно проверяет все полюса `w_ca3_attractors` путём пакетной генерации их траекторий из `w_dend_out`
        и семантического само-замыкания (`self_closure >= 0.45` со своим собственным `w_ca3_sdr` + `grammar_coherent`).
        Апоптотически удаляет повреждённые фоновые полюса («окрошку» из OpenWebText), чтобы они не засоряли `CA3` и `w_core_dend_out`."""
        ro = self.dendritic_plateau_readout
        n_before = int(ro.w_ca3_attractors.shape[0])
        n_act = len(ro.col_to_tok)
        if n_before == 0 or n_act == 0:
            return {"poles_before": n_before, "poles_after": n_before, "pruned_garbage_poles": 0}

        if not getattr(self, "learning_enabled", True):
            return {"poles_before": n_before, "poles_after": n_before, "pruned_garbage_poles": 0}
        keep_indices: List[int] = []
        with torch.no_grad():
            q_mat = F.normalize(ro.w_ca3_attractors, p=2, dim=-1)
            vec_bank = torch.stack([self.get_vec64(ro.col_to_tok[c]) for c in range(n_act)])

            hist_vecs: List[torch.Tensor] = []
            gen_cols: List[torch.Tensor] = []
            # The generated fragment is truncated to at most eight tokens
            # below, while restored/test readouts may have a shorter positional
            # table than the historical 40-token horizon. Never index beyond
            # the position vectors actually owned by this readout.
            generation_positions = min(40, int(ro.pos_phase_vecs.shape[0]))
            for pos_idx in range(generation_positions):
                vp2 = q_mat if pos_idx < 3 else hist_vecs[-3]
                vp1 = q_mat if pos_idx < 2 else hist_vecs[-2]
                vc = q_mat if pos_idx < 1 else hist_vecs[-1]
                p_vec = ro.pos_phase_vecs[pos_idx].unsqueeze(0)
                b1 = torch.roll(vp1, shifts=2, dims=-1) * torch.roll(vc, shifts=1, dims=-1) * p_vec * q_mat
                b2 = torch.roll(vp2, shifts=3, dims=-1) * torch.roll(vc, shifts=1, dims=-1) * torch.roll(q_mat, shifts=4, dims=-1)
                b3 = vc * p_vec * torch.roll(q_mat, shifts=2, dims=-1)
                b4 = torch.roll(vp1, shifts=1, dims=-1) * p_vec * q_mat
                holo_in = F.normalize(torch.cat([b1, b2, b3, b4], dim=-1), p=2, dim=-1)
                raw_d = F.relu(holo_in @ ro.w_basal_branch)
                top_v, top_i = torch.topk(raw_d, k=min(32, ro.d_dend), dim=-1)
                d_sparse = torch.zeros_like(raw_d)
                d_sparse.scatter_(1, top_i, top_v * top_v)
                d_nmda = F.normalize(d_sparse, p=2, dim=-1)
                logits = torch.stack([ro._sparse_logits(d, ro.w_dend_out, n_act)
                                      + 0.35 * ro._sparse_logits(d, ro.w_core_dend_out, n_act) for d in d_nmda])
                best_c = torch.argmax(logits, dim=-1)
                gen_cols.append(best_c)
                hist_vecs.append(vec_bank.index_select(0, best_c))

            gen_mat = torch.stack(gen_cols, dim=1).tolist()
            for idx, cols in enumerate(gen_mat):
                tids = [ro.col_to_tok[c] for c in cols]
                cut: List[int] = []
                for t in tids:
                    cut.append(t)
                    if len(cut) >= 8 and self.decode_token(t).strip().endswith((".", "!", "?")):
                        break
                txt = self.decode_tokens(cut).strip()
                if not bool(evaluate_grammar_and_artifacts(txt, min_words=5)["grammar_coherent"]):
                    continue
                if idx < ro.w_ca3_sdr.shape[0]:
                    gen_sdr = ro._compute_cortical_sdr2048(cut, normalize=True)
                    pole_sdr = F.normalize(ro.w_ca3_sdr[idx].float() + 1e-8, p=2, dim=0)
                    self_closure = float(torch.dot(gen_sdr, pole_sdr).item())
                    if self_closure >= 0.45:
                        keep_indices.append(idx)
                else:
                    keep_indices.append(idx)

            if keep_indices and len(keep_indices) < n_before:
                from .sleep import retain_ca3_pole_identity
                retain_ca3_pole_identity(self, keep_indices)

        n_after = int(ro.w_ca3_attractors.shape[0])
        return {
            "poles_before": n_before,
            "poles_after": n_after,
            "pruned_garbage_poles": n_before - n_after,
        }

    def _detect_tpj_shift_mode(self, stimulus_ids: List[int]) -> str:
        stim_set = set(int(t) for t in stimulus_ids)
        has_1st = bool(stim_set & self.ba44_syntax_bridge.tpj_1st_trigger_ids)
        if not has_1st and bool(stim_set & self.ba44_syntax_bridge.tpj_3rd_fem_trigger_ids):
            return "feminine_3rd_she_her"
        if not has_1st and bool(stim_set & self.ba44_syntax_bridge.tpj_3rd_trigger_ids):
            return "masculine_3rd_he_his"
        return "none"

    def _build_response_passport(
        self,
        stimulus_ids: List[int],
        proportional_gate_zone: str,
        son_vte_grounding: str,
        think_trace: str = "",
        episodic_recall: bool = False,
        endogenous_cortical_think: bool = False,
        counterfactual_simulation: bool = False,
        thalamic_speech_act: str = "ACT_DIRECT_RECALL",
        arcuate_injections: int = 0,
        ba44_bridge: str = "",
    ) -> Dict[str, object]:
        """Формирует детерминированный проверяемый Паспорт Ответа (`response_passport`),
        фиксирующий путь к мастер-чекпоинту, индексы и значимости выбранных полюсов `CA3`,
        динамическую траекторию 16 колонок коры (`cortical_trajectory_trace`), речевой акт `MD-Thalamus`
        и точный список всех сработавших биофизических механизмов."""
        return {
            "master_ckpt": str(getattr(self, "loaded_checkpoint_path", "")),
            "selected_ca3_pole_indices": list(getattr(self, "last_selected_ca3_pole_indices", [])),
            "selected_ca3_pole_saliences": list(getattr(self, "last_selected_ca3_pole_saliences", [])),
            "selected_ca3_pole_resonances": list(getattr(self, "last_selected_ca3_pole_resonances", [])),
            "proportional_gate_zone": proportional_gate_zone,
            "thalamic_speech_act": thalamic_speech_act,
            "cortical_trajectory_trace": list(getattr(self, "last_cortical_trajectory_trace", [])),
            "think_trace": think_trace,
            "mechanisms_triggered": {
                "identity_profile": bool(getattr(self, "last_identity_profile_used", False)),
                "tpj_shift": self._detect_tpj_shift_mode(stimulus_ids),
                "consolidated_schema_boost": bool(getattr(self, "last_consolidated_schema_boost_used", False)),
                "son_vte_grounding": son_vte_grounding,
                "episodic_recall": bool(episodic_recall),
                "endogenous_cortical_think": bool(endogenous_cortical_think),
                "counterfactual_simulation": bool(counterfactual_simulation),
                "arcuate_synaptic_pointer": bool(arcuate_injections > 0),
                "ba44_syntax_bridge": ba44_bridge,
            },
        }

    def _attempt_endogenous_cortical_think_reformulation(
        self,
        user_utterance: str,
        slot_bindings: Dict[str, str],
        max_tokens: int = 64,
    ) -> Optional[Dict[str, object]]:
        """Пропорциональный Эпистемический Гейт (`Zone 2 — THINK: 'I know X as Y'`):
        Разделяет «не знаю (`Zone 3`)» и «знаю концепт $X$ в самоорганизовавшейся коре/слотах/графе, но не нашла
        готовой заученной формулировки в `CA3` для короткого или нестандартного вопроса (`Zone 2`)».
        Вместо того чтобы просить пользователя `share the key mechanism`, запускает внутренний цикл `THINK`,
        находит канонический концепт $Y$, синтезирует его кортикальную схему с подстановкой $X$ и отвечает:
        `'I know <X> as <Y>: <synthesized_explanation>'`."""
        resolved_x: Optional[str] = None
        resolved_y: Optional[str] = None
        schema_cue_str: Optional[str] = None
        think_trace: str = ""

        ext_fn = getattr(self, "external_think_resolver_fn", None)
        if callable(ext_fn):
            ext_info = ext_fn(user_utterance)
            if isinstance(ext_info, dict) and bool(ext_info.get("known_in_cortex")):
                if "direct_graph_sentence" in ext_info:
                    gx = str(ext_info["query_concept_x"])
                    gy = str(ext_info["canonical_concept_y"])
                    gsent = str(ext_info["direct_graph_sentence"])
                    body_low = gsent[0].lower() + gsent[1:] if len(gsent) > 1 else gsent
                    result = {
                        "response_text": f"I know {gx} as {gy}: {body_low}",
                        "think_trace": str(ext_info.get("think_trace", f"Zone2_WorldGraphThink: {gx} -> {gy}")),
                        "bindings": {gy: gx},
                    }
                    check = self.evaluate_semantic_pole_closure_and_grounding(user_utterance, result["response_text"])
                    return result if bool(check["grounded"]) else None
                resolved_x = str(ext_info["query_concept_x"])
                resolved_y = str(ext_info["canonical_concept_y"])
                cues = ext_info.get("schema_cue_words", [])
                schema_cue_str = " ".join(cues[:6]) if isinstance(cues, list) and cues else resolved_y
                think_trace = str(ext_info.get("think_trace", f"Zone2_STDPThink: {resolved_x} -> {resolved_y}"))

        if resolved_x is None and slot_bindings:
            for canon_y, user_x in slot_bindings.items():
                resolved_y = canon_y
                resolved_x = user_x
                schema_cue_str = canon_y
                think_trace = f"Zone2_RoleSlotThink: resolved known entity {user_x!r} -> canonical role {canon_y!r}"
                break

        if resolved_x is None or resolved_y is None or not schema_cue_str:
            return None

        cue_ids = self.encode_text(schema_cue_str)
        cue_vec = self.compute_stimulus_vec64(cue_ids)
        cue_sdr = self.dendritic_plateau_readout._compute_cortical_sdr2048(cue_ids, normalize=False)
        pole_y, pole_info = self.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(
            cue_vec,
            q_sdr2048=cue_sdr,
        )
        res_score = float(pole_info[0][0]) if pole_info else 0.0
        self._record_pole_telemetry_from_vectors([pole_y], [round(res_score, 4)])

        merged_bindings = dict(slot_bindings)
        merged_bindings[resolved_y] = resolved_x
        arc_map = self.role_filler_binder.build_arcuate_token_pointer_map(merged_bindings, self.encode_text)
        synth_ids, _, _ = self._synthesize_single_beam_from_weights_only(
            q_vec=pole_y,
            l5_vec=F.normalize(torch.roll(pole_y, shifts=1, dims=-1), p=2, dim=-1),
            onset_pair=(0, 0),
            temperature_jitter=0.0,
            max_tokens=max_tokens,
            use_ngrams=False,
            arcuate_pointer_map=arc_map,
        )
        u_ids = self.encode_text(user_utterance)
        synth_ids = self.ba44_syntax_bridge.apply_tpj_deictic_perspective_shift(
            clause_ids=synth_ids,
            stimulus_ids=u_ids,
            decode_fn=self.decode_token,
        )
        body_txt = self.decode_tokens(synth_ids).strip()
        if not body_txt or not bool(evaluate_grammar_and_artifacts(body_txt)["grammar_coherent"]):
            return None
        body_low = body_txt[0].lower() + body_txt[1:] if len(body_txt) > 1 else body_txt
        result = {
            "response_text": f"I know {resolved_x} as {resolved_y}: {body_low}",
            "think_trace": think_trace,
            "bindings": merged_bindings,
            "pole_vec": pole_y,
        }
        check = self.evaluate_semantic_pole_closure_and_grounding(user_utterance, result["response_text"])
        return result if bool(check["grounded"]) else None

    def _language_vte_candidate_vector(
        self, query_vec: torch.Tensor, candidate_token_ids: List[int],
    ) -> torch.Tensor:
        """Represent an empty candidate as silence, not the tokenizer's fallback token."""
        if not candidate_token_ids:
            return torch.zeros_like(query_vec)
        return self.compute_stimulus_vec64(candidate_token_ids).to(query_vec)

    def _export_language_generation_transaction_state(self) -> Dict[str, object]:
        """Capture mutable runtime state for one all-or-rollback decode attempt.

        The language snapshot contains the causal dynamic compartments, clocks
        and RNG, but intentionally omits large durable matrices. Inference keeps
        those matrices frozen; explicit online teaching is committed before
        this transaction starts. Root-level generation telemetry and dialogue
        state are included because a late exception must not leave a partial
        response trace or observed-history write behind.
        """
        generation_fields = {
            "_language_last_apical_gate", "_language_last_episode_conflict",
            "_language_conflict_streak", "_language_last_conflict",
            "_tdr_index_cache", "_neuromod_reference", "_apical_episode_cache",
        }
        root_paths = sorted(
            (name,) for name in vars(self)
            if name.startswith(("last_", "_last_")) or name in generation_fields
        )
        for name in (
            "dialogue_state", "last_ba44_syntax_trace", "last_identity_profile_used",
            "_language_abstain_requested",
            *sorted(generation_fields),
        ):
            if (name,) not in root_paths:
                root_paths.append((name,))
        return {
            "runtime_version": 1,
            "language": self.export_language_dynamic_state(include_synapse_matrices=False),
            "root": export_runtime_paths(self, root_paths),
            "root_attribute_names": tuple(vars(self)),
            "has_external_epoch": hasattr(self, "external_scco_epoch"),
            "external_epoch": getattr(self, "external_scco_epoch", None),
        }

    def _restore_language_generation_transaction_state(self, state: Dict[str, object]) -> None:
        if state.get("runtime_version") != 1:
            raise ValueError("Unsupported language generation transaction snapshot")
        self.load_language_dynamic_state(state["language"])
        root_state = state["root"]
        restored_root_names = {path[0] for path in root_state["paths"] if len(path) == 1}
        # A failed decode may create transient telemetry/cache attributes which
        # did not exist in the before-image. None belong to committed organism
        # state until the whole decoder operation succeeds.
        original_root_names = set(state["root_attribute_names"])
        for name in list(vars(self)):
            if name not in original_root_names and name not in restored_root_names:
                delattr(self, name)
        load_runtime_paths(self, root_state, reuse_current_tensors=True)
        if state.get("has_external_epoch"):
            self.external_scco_epoch = state["external_epoch"]

    @compact_generation_snapshots()
    def pure_neural_generate_response(
        self,
        user_utterance: str,
        max_tokens: int = 64,
        use_ngrams: Optional[bool] = None,
        enable_multi_hop: bool = False,
        enable_active_inference: bool = False,
        enable_episode_chain: bool = False,
        role_filler_bindings: Optional[Dict[str, str]] = None,
        *,
        beam_width: int = 1,
        branch_factor: int = 1,
        mesh_recovery_extra_windows: int = 0,
        query_preparation_mode: str = "native",
        release_adaptation: bool = True,
    ) -> Dict[str, object]:
        """Generate one neural response atomically while retaining success state.

        Explicit online teaching from the user utterance is its own learning
        operation and commits before decoding. The decoder's mutable runtime is
        rolled back if any later generation stage raises; a successful response
        keeps the selected beam's dynamic state for the next turn.

        ``mesh_recovery_extra_windows`` opts into bounded extra cortical dwell
        windows when the production mesh receives no final zonal event. The
        default zero preserves the existing generation policy.
        """
        require_quiescent_prediction_credit(self.spiking_language_loop, "language generation")
        # Admit the decoder budget before any explicit online teaching. A bad
        # budget must not become a successful imprint followed by a failed (or
        # silently truncated) decode. Preserve the existing zero budget.
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens must be a nonnegative integer")
        for name, value in (("beam_width", beam_width), ("branch_factor", branch_factor)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8:
                raise ValueError(f"{name} must be an integer in [1, 8]")
        if (isinstance(mesh_recovery_extra_windows, bool)
                or not isinstance(mesh_recovery_extra_windows, int)
                or not 0 <= mesh_recovery_extra_windows <= 16):
            raise ValueError("mesh_recovery_extra_windows must be an integer in [0, 16]")
        if query_preparation_mode not in self.QUERY_PREPARATION_MODES:
            raise ValueError(
                f"query_preparation_mode must be one of {sorted(self.QUERY_PREPARATION_MODES)}")
        if type(release_adaptation) is not bool:
            raise TypeError("release_adaptation must be boolean")
        started_at = time.perf_counter()
        imprinted = self._online_dopamine_imprint_from_user(user_utterance)
        transaction_state = self._export_language_generation_transaction_state()
        try:
            result = self._pure_neural_generate_response_impl(
                user_utterance,
                max_tokens=max_tokens,
                use_ngrams=use_ngrams,
                enable_multi_hop=enable_multi_hop,
                enable_active_inference=enable_active_inference,
                enable_episode_chain=enable_episode_chain,
                role_filler_bindings=role_filler_bindings,
                beam_width=beam_width,
                branch_factor=branch_factor,
                _mesh_recovery_extra_windows=mesh_recovery_extra_windows,
                _preimprinted_tokens=imprinted,
                _started_at=started_at,
                query_preparation_mode=query_preparation_mode,
                release_adaptation=release_adaptation,
            )
            result["query_preparation_mode"] = query_preparation_mode
            return result
        except BaseException as generation_error:
            try:
                # Generation entered quiescent; discard only a receipt that
                # arose within the failed transaction.
                _PREDICTIONS.pop(self.spiking_language_loop, None)
                self._restore_language_generation_transaction_state(transaction_state)
            except BaseException as rollback_error:
                self._generation_rollback_failed = {
                    "generation_error": f"{type(generation_error).__name__}: {generation_error}",
                    "rollback_error": f"{type(rollback_error).__name__}: {rollback_error}",
                }
                raise RuntimeError(
                    "language generation failed and runtime rollback was incomplete: "
                    f"{type(rollback_error).__name__}: {rollback_error}"
                ) from rollback_error
            raise

    def _pure_neural_generate_response_impl(
        self,
        user_utterance: str,
        max_tokens: int = 64,
        use_ngrams: Optional[bool] = None,
        enable_multi_hop: bool = False,
        enable_active_inference: bool = False,
        enable_episode_chain: bool = False,
        role_filler_bindings: Optional[Dict[str, str]] = None,
        *,
        beam_width: int = 1,
        branch_factor: int = 1,
        _mesh_recovery_extra_windows: int = 0,
        _preimprinted_tokens: Optional[int] = None,
        _started_at: Optional[float] = None,
        query_preparation_mode: str = "native",
        release_adaptation: bool = True,
    ) -> Dict[str, object]:
        r"""Generate through the contextual spiking mesh and its single token decoder.

        `use_ngrams` is retained as a reported legacy request but cannot switch
        production generation to the archived candidate-scoring route.
        Grounding remains passive telemetry and cannot reject or rewrite output."""
        for name, value in (("beam_width", beam_width), ("branch_factor", branch_factor)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 8:
                raise ValueError(f"{name} must be an integer in [1, 8]")
        t0 = time.perf_counter() if _started_at is None else float(_started_at)
        self.last_cortical_trajectory_trace = []
        self.last_ba44_syntax_trace = []
        self.last_token_evidence_trace = []
        self.spiking_language_loop.last_spike_raster = torch.empty((0, self.moe_cortex.n_columns))
        legacy_ngram_requested = self.use_ngrams if use_ngrams is None else bool(use_ngrams)
        # The contextual mesh decoder is the sole production language route.
        ngrams_enabled = False
        self.last_arcuate_token_injections = 0
        self.last_reafferent_stranger_interventions = 0
        imprinted = (self._online_dopamine_imprint_from_user(user_utterance)
                     if _preimprinted_tokens is None else int(_preimprinted_tokens))

        u_ids = self.encode_text(user_utterance)
        q_raw_vec = self.compute_stimulus_vec64(u_ids)

        # А. Проверка мета-запроса к Эпизодическому Графу Рабочей Памяти Диалога (BA46 Episodic Graph):
        if self.dialogue_state.is_episodic_history_query(user_utterance):
            ep_resp = self.dialogue_state.synthesize_observed_history_response(user_utterance)
            passport = self._build_response_passport(
                stimulus_ids=u_ids,
                proportional_gate_zone="ZONE_1_EPISODIC_RECALL",
                son_vte_grounding="observed_conversation_history",
                think_trace=f"BA46_EpisodicGraph: recalled {len(self.dialogue_state.episodic_turns)} turns",
                episodic_recall=True,
            )
            # Recall is an observed-history response, not a new grounded
            # conclusion. Record the interaction only in the observational log.
            if not int(getattr(self, "_evaluation_depth", 0)):
                self.dialogue_state.record_observed_turn(
                    user_utterance, ep_resp, grounded=False,
                    evidence_kind="observed_conversation_history",
                    route="episodic_memory_recall", response_passport=passport,
                    stimulus_vec64=q_raw_vec)
            return {
                "stimulus": user_utterance,
                "ngrams_mode": "OFF (Episodic Working Memory Graph Recall)",
                "active_moe_columns": [],
                "conversational_domain": "episodic_working_memory",
                "remembered_user_name": self.dialogue_state.user_name,
                "role_filler_bindings_applied": {},
                "arcuate_token_pointer_injections": 0,
                "reafferent_stranger_check_interventions": 0,
                "episode_chain_sentences_generated": 1,
                "multi_hop_rollout_used": False,
                "active_inference_clarification_triggered": False,
                "endogenous_cortical_think_triggered": False,
                "ca3_top1_resonance": None,
                "epistemic_uncertainty": None,
                "decoder_executed": False,
                "physical_metrics_available": False,
                "cortical_moe_branch_profile": {},
                "ba44_syntax_bridge_connector": "",
                "swr_consolidated_into_nmda_matrix": False,
                "mesh_recovery": {
                    "enabled": _mesh_recovery_extra_windows > 0,
                    "executed": False,
                    "extra_windows_per_silent_token_cap": int(
                        _mesh_recovery_extra_windows),
                    "extra_windows_used": 0,
                    "extra_ticks_used": 0,
                },
                "online_dopamine_imprinted_tokens": imprinted,
                "vte_beams_evaluated": [],
                "selected_beam_idx": 0,
                "generation_route": "episodic_memory_recall",
                "main_beam_entered": False,
                "main_beam_tokens": 0,
                "stopped_naturally_by_son_eos": False,
                "learned_eos_selected": False,
                "eos_selected": False,
                "generation_finish_reason": "observed_memory_recall",
                "generated_tokens_count": len(self.encode_text(ep_resp)),
                "returned_text_token_count": len(self.encode_text(ep_resp)),
                "pure_weight_generated_response": ep_resp,
                "response_passport": passport,
                "stored_sentence_chains_in_class": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # A new external utterance begins a fresh sensory episode. Release
        # only fast ALIF threshold adaptation accumulated by the prior wave;
        # preserve slow intrinsic calibration, learned weights, chemistry and
        # recurrent mesh state. This prevents a just-trained cortex from
        # carrying its last-spike threshold into the first decoder dwell.
        fast_adaptation_release = (self.moe_cortex.release_fast_spike_adaptation()
                                   if release_adaptation else
                                   {"applied": False, "mechanism": "preserve_continuous_alif"})

        slot_bindings = self.role_filler_binder.extract_slot_bindings(user_utterance)
        slot_bindings.update(role_filler_bindings or {})
        # Role/filler bindings remain part of query/context preparation. They
        # no longer replace decoder-selected canonical tokens in the motor
        # buffer; the mesh decoder owns every emitted surface token.
        arcuate_pointer_map: Dict[int, Tuple[int, List[int]]] = {}
        q_vec, ca3_clause_poles, moe_out = self._prepare_language_query(
            user_utterance, q_raw_vec, use_ngrams=ngrams_enabled,
            enable_multi_hop=enable_multi_hop, role_filler_bindings=slot_bindings, fast=True,
            query_preparation_mode=query_preparation_mode)

        if imprinted > 0:
            self.last_identity_profile_used = True

        col_names = [f"{c.zcfg.name}_{idx}" for idx, c in enumerate(self.moe_cortex.columns)]
        cortical_branch_profile = self.dendritic_plateau_readout.compute_cortical_moe_branch_profile(
            q_vec=q_vec,
            expert_gates=moe_out.gating_weights,
            expert_names=col_names,
        )

        # Эпистемическая оценка — только телеметрия. Низкий резонанс не
        # подменяет декодер THINK/clarification-шаблоном и не блокирует beam.
        epistemic_uncertainty = round(max(0.0, 1.0 - min(1.0, self.last_ca3_top1_resonance / 0.55)), 4)
        l5_vec = F.normalize(torch.roll(q_vec, shifts=1, dims=-1), p=2, dim=-1)
        self.son_column.reset_for_new_stimulus(q_vec, initial_epistemic_drive=1.0)

        if ngrams_enabled:
            scored_onsets: List[Tuple[float, Tuple[int, int]]] = []
            for op_pair, ctx_v in self.onset_pair_ctx_vec.items():
                cos_on = float(torch.dot(q_vec, ctx_v).item())
                g_on = self.onset_pair_synapses.get(op_pair[0], {}).get(op_pair[1], 1.0)
                scored_onsets.append((cos_on * 3.5 + 0.25 * g_on, op_pair))
            scored_onsets.sort(key=lambda kv: kv[0], reverse=True)
            top_onsets = [pair for _, pair in scored_onsets[:3]] or [(262, 318)]
        else:
            top_onsets = [(0, 0)]

        vte_candidates: List[Tuple[str, List[int], torch.Tensor, float, float]] = []
        beams_stopped: List[bool] = []
        beam_dynamic_states: Dict[int, Dict[str, object]] = {}
        beam_sequence_scores: Dict[int, float] = {}
        beam_decision_counts: Dict[int, int] = {}
        beam_evidence_traces: Dict[int, List[Dict[str, object]]] = {}
        beam_grounding_results: Dict[int, Dict[str, object]] = {}
        beam_finish_reasons: Dict[int, str] = {}
        ba44_bridge_used = ""
        for b_idx, on_pair in enumerate(top_onsets):
            jitter = 0.0 if (b_idx == 0 or not ngrams_enabled) else (0.03 * b_idx)
            ptr_arg = arcuate_pointer_map if ngrams_enabled and b_idx == 0 else None
            if ngrams_enabled and len(ca3_clause_poles) > 1:
                clause_parts: List[List[int]] = []
                total_sup = 0.0
                stopped_flag = False
                for p_pole in ca3_clause_poles:
                    part_ids, part_sup, part_stop = self._synthesize_single_beam_from_weights_only(
                        q_vec=p_pole,
                        l5_vec=F.normalize(torch.roll(p_pole, shifts=1, dims=-1), p=2, dim=-1),
                        onset_pair=(0, 0),
                        temperature_jitter=jitter,
                        max_tokens=max_tokens,
                        use_ngrams=False,
                        arcuate_pointer_map=ptr_arg,
                    )
                    part_ids = self.ba44_syntax_bridge.apply_tpj_deictic_perspective_shift(
                        clause_ids=part_ids,
                        stimulus_ids=u_ids,
                        decode_fn=self.decode_token,
                    )
                    if not clause_parts or part_ids != clause_parts[0]:
                        clause_parts.append(part_ids)
                        total_sup += part_sup
                        stopped_flag = stopped_flag or part_stop == "learned_eos"

                if len(clause_parts) >= 2:
                    bridge_phrase, bridge_ids, _ = self.ba44_syntax_bridge.select_bridge_tokens_between_attractors(
                        pole1_vec=ca3_clause_poles[0],
                        pole2_vec=ca3_clause_poles[1],
                        stimulus_ids=u_ids,
                        get_vec64_fn=self.get_vec64,
                    )
                    ba44_bridge_used = bridge_phrase
                    beam_ids = self.ba44_syntax_bridge.bridge_two_attractor_clauses_in_ba44(
                        clause1_ids=clause_parts[0],
                        clause2_ids=clause_parts[1],
                        bridge_token_ids=bridge_ids,
                        decode_fn=self.decode_token,
                        bridge_phrase=bridge_phrase,
                        stimulus_ids=u_ids,
                    )
                    beam_ids = self.ba44_syntax_bridge.apply_tpj_deictic_perspective_shift(
                        clause_ids=beam_ids,
                        stimulus_ids=u_ids,
                        decode_fn=self.decode_token,
                    )
                else:
                    beam_ids = clause_parts[0] if clause_parts else []
                syn_sup = total_sup / max(1, len(clause_parts))
            else:
                if not ngrams_enabled:
                    mesh_query = self._decoder_query(q_vec, ca3_clause_poles)
                    neural_beams = self._synthesize_neural_beam_search(
                        q_vec=mesh_query,
                        l5_vec=l5_vec,
                        onset_pair=on_pair,
                        max_tokens=max_tokens,
                        arcuate_pointer_map=ptr_arg,
                        beam_width=beam_width,
                        branch_factor=branch_factor,
                        mesh_recovery_extra_windows=_mesh_recovery_extra_windows,
                    )
                    prepared_beams: List[Tuple[Dict[str, object], List[int], Dict[str, object]]] = []
                    for neural_beam in neural_beams:
                        candidate_ids = list(neural_beam["out_ids"])
                        if bool(neural_beam.get("completion_success", False)):
                            grounding = self.evaluate_semantic_pole_closure_and_grounding(
                                question_text=user_utterance,
                                response_text=self.decode_tokens(candidate_ids).strip(),
                                pole_salience=max(self.last_selected_ca3_pole_saliences, default=1.0),
                            )
                        else:
                            grounding = {
                                "grounded": False,
                                "semantic_closure_score": 0.0,
                                "reason": "unfinished_beam",
                            }
                        prepared_beams.append((neural_beam, candidate_ids, grounding))
                    for neural_idx, (neural_beam, beam_ids, grounding) in enumerate(prepared_beams):
                        candidate_idx = len(vte_candidates)
                        syn_sup = float(neural_beam.get("mean_syn_support", 0.0))
                        beam_vec = self._language_vte_candidate_vector(q_vec, beam_ids)
                        vte_candidates.append((
                            f"ngrams_OFF_stateful_neural_beam_{b_idx}_{neural_idx}",
                            beam_ids, beam_vec, syn_sup, 0.05,
                        ))
                        beams_stopped.append(bool(neural_beam["stopped_by_son"]))
                        beam_dynamic_states[candidate_idx] = neural_beam["dynamic_state"]  # type: ignore[assignment]
                        beam_sequence_scores[candidate_idx] = float(neural_beam["normalized_score"])
                        beam_decision_counts[candidate_idx] = int(neural_beam.get("decision_count", 0))
                        beam_evidence_traces[candidate_idx] = list(
                            neural_beam.get("evidence_trace", []))
                        beam_grounding_results[candidate_idx] = grounding
                        beam_finish_reasons[candidate_idx] = str(neural_beam["finish_reason"])
                    continue
                beam_ids, syn_sup, finish_reason = self._synthesize_single_beam_from_weights_only(
                    q_vec=q_vec,
                    l5_vec=l5_vec,
                    onset_pair=on_pair,
                    temperature_jitter=jitter,
                    max_tokens=max_tokens,
                    use_ngrams=ngrams_enabled,
                    arcuate_pointer_map=ptr_arg,
                )
                stopped_flag = finish_reason == "learned_eos"
                beam_finish_reasons[len(vte_candidates)] = finish_reason
                beam_ids = self.ba44_syntax_bridge.apply_tpj_deictic_perspective_shift(
                    clause_ids=beam_ids,
                    stimulus_ids=u_ids,
                    decode_fn=self.decode_token,
                )
            beam_vec = self._language_vte_candidate_vector(q_vec, beam_ids)
            mode_lbl = "ngrams_ON_beam" if ngrams_enabled else "ngrams_OFF_pure_dendritic_matrix_beam"
            vte_candidates.append((f"{mode_lbl}_{b_idx}", beam_ids, beam_vec, syn_sup, 0.05))
            beams_stopped.append(stopped_flag)

        best_idx, vte_logs = self.son_column.evaluate_vte_inner_speech_trajectories(
            stimulus_vec64=q_vec,
            candidate_trajectories=vte_candidates,
        )
        if beam_sequence_scores and len(beam_sequence_scores) == len(vte_candidates):
            for log in vte_logs:
                candidate_idx = int(log["trajectory_idx"])
                sequence_score = beam_sequence_scores[candidate_idx]
                # Use full native score precision through both stages. The
                # historical display fields remain rounded for compatibility.
                son_score = float(log["son_free_energy_F_raw"])
                combined_score = son_score + 0.35 * math.tanh(-sequence_score / 4.0)
                if not math.isfinite(combined_score):
                    raise ValueError("VTE combined selection score must be finite")
                log["sequence_normalized_score"] = round(sequence_score, 6)
                log["sequence_normalized_score_raw"] = sequence_score
                log["combined_selection_score"] = round(combined_score, 6)
                log["combined_selection_score_raw"] = combined_score
                log["pre_vte_grounded"] = bool(beam_grounding_results[candidate_idx]["grounded"])
                log["beam_finish_reason"] = beam_finish_reasons[candidate_idx]
            best_idx = min(
                range(len(vte_logs)),
                key=lambda idx: (float(vte_logs[idx]["combined_selection_score_raw"]), idx),
            )
        self.son_column.note_vte_selection(best_idx)
        self._restore_selected_beam_state(best_idx, beam_dynamic_states)
        if best_idx in beam_evidence_traces:
            self._commit_token_evidence_trace(beam_evidence_traces[best_idx])
        chosen_ids = list(vte_candidates[best_idx][1])
        sentences_generated = 1
        initial_finish_reason = beam_finish_reasons.get(best_idx, "composite_clause_controls")
        final_finish_reason = initial_finish_reason
        segment_finish_reasons = [initial_finish_reason]

        # Г. ИЕРАРХИЧЕСКАЯ ЦЕПОЧКА ЭПИЗОДОВ В CA3 (Sequential Attractor Chains, Point 4):
        wants_paragraph = enable_episode_chain or any(
            m in user_utterance.lower() for m in ("in detail", "elaborate", "full paragraph", "two sentences")
        )
        if (wants_paragraph and not ngrams_enabled and len(ca3_clause_poles) == 1
                and initial_finish_reason == "learned_eos"):
            next_ep_pole = self.dendritic_plateau_readout.get_linked_next_episode_pole(ca3_clause_poles[0])
            remaining_budget = max(
                0, int(max_tokens) - int(beam_decision_counts.get(best_idx, len(chosen_ids))))
            if next_ep_pole is not None and remaining_budget > 0:
                chain_query = F.normalize(q_vec + next_ep_pole.to(q_vec), p=2, dim=0)
                continuation_beams = self._synthesize_neural_beam_search(
                    q_vec=chain_query,
                    l5_vec=F.normalize(torch.roll(next_ep_pole, shifts=1, dims=-1), p=2, dim=-1),
                    max_tokens=remaining_budget,
                    arcuate_pointer_map=None,
                    beam_width=beam_width,
                    branch_factor=branch_factor,
                    initial_role_state_ids=chosen_ids,
                    mesh_recovery_extra_windows=_mesh_recovery_extra_windows,
                )
                sent2_ids = (self._commit_continuation_beam(continuation_beams[0])
                             if continuation_beams else [])
                if continuation_beams:
                    final_finish_reason = str(continuation_beams[0].get(
                        "finish_reason", "empty_distribution"))
                    segment_finish_reasons.append(final_finish_reason)
                if sent2_ids:
                    chosen_ids.extend(sent2_ids)
                    sentences_generated = 2

        response_text = self.decode_tokens(chosen_ids).strip()
        # Legacy field name retained for checkpoint compatibility; no sanitizer
        # rewrites this draft anymore.
        self.last_pre_sanitizer_draft = response_text
        top_pole_sal = max(self.last_selected_ca3_pole_saliences, default=1.0)
        sem_check = self.evaluate_semantic_pole_closure_and_grounding(
            question_text=user_utterance,
            response_text=response_text,
            pole_salience=top_pole_sal,
        )
        recovery_rows = [
            ledger.get("adaptive_dwell", {})
            for ledger in self.last_token_evidence_trace
            if isinstance(ledger, dict)
            and isinstance(ledger.get("adaptive_dwell"), dict)
        ]
        recovery_windows_used = sum(
            int(row.get("recovery_extra_windows_used", 0)) for row in recovery_rows)
        recovery_extra_ticks = 0
        for row in recovery_rows:
            windows = row.get("recovery_windows", [])
            if not isinstance(windows, list) or not windows:
                continue
            first_ticks = int(windows[0].get("actual_ticks", 0))
            recovery_extra_ticks += max(
                0, int(row.get("recovery_total_ticks", first_ticks)) - first_ticks)
        closure_score_val = float(sem_check["semantic_closure_score"])  # type: ignore[arg-type]
        generation_verification = {
            "semantic_grounding": dict(sem_check),
            "selected_beam_grounding": dict(beam_grounding_results.get(best_idx, {})),
            "enforced": False,
            "role": "passive_diagnostic",
        }

        arc_inj = max(0, self.last_arcuate_token_injections // max(1, len(top_onsets)))
        passport = self._build_response_passport(
            stimulus_ids=u_ids,
            proportional_gate_zone="NEURAL_DECODER",
            son_vte_grounding="passive_diagnostic_only",
            think_trace=f"Zone1_DirectRecall: poles={self.last_selected_ca3_pole_indices} sal={self.last_selected_ca3_pole_saliences} closure={closure_score_val:.2f}",
            arcuate_injections=arc_inj,
            ba44_bridge=ba44_bridge_used,
        )
        passport.update({
            "grounding_enforced": False,
            "grounding": generation_verification,
        })

        # A generated answer is not an observation, even if a verifier accepts it.
        # SWR learning is permitted only through explicit source-backed training.
        swr_consolidated = False

        return {
            "stimulus": user_utterance,
            "ngrams_mode": "OFF (Contextual Spiking Mesh Decoder)",
            "legacy_ngram_request": {"requested": bool(legacy_ngram_requested),
                                     "active": False,
                                     "reason": "single production mesh route"},
            "active_moe_columns": moe_out.active_expert_names,
            "conversational_domain": self.dialogue_state.active_domain,
            "remembered_user_name": self.dialogue_state.user_name,
            "role_filler_bindings_applied": slot_bindings,
            "arcuate_token_pointer_injections": arc_inj,
            "reafferent_stranger_check_interventions": self.last_reafferent_stranger_interventions,
            "reafferent_stranger_check_enabled": False,
            "anti_repeat_heuristics_enabled": False,
            "language_conflict_abstention": {
                "configured": bool(getattr(self, "language_conflict_arbitration", False)),
                "proposed": bool(getattr(self, "_language_abstain_requested", False)),
                "enforced": False,
            },
            "episode_chain_sentences_generated": sentences_generated,
            "episode_chain_segments_generated": sentences_generated,
            "episode_chain_eos_completed_segments": sum(
                reason == "learned_eos" for reason in segment_finish_reasons),
            "multi_hop_rollout_used": self.last_multi_hop_used,
            "active_inference_clarification_triggered": False,
            "endogenous_cortical_think_triggered": False,
            "ca3_top1_resonance": self.last_ca3_top1_resonance,
            "epistemic_uncertainty": epistemic_uncertainty,
            "generation_verification": generation_verification,
            "cortical_moe_branch_profile": cortical_branch_profile,
            "ba44_syntax_bridge_connector": ba44_bridge_used,
            "ba44_syntax_enabled": bool(getattr(self, "ba44_syntax_enabled", False)),
            "ba44_syntax_telemetry": dict(getattr(self, "last_ba44_syntax_report", {})),
            "ba44_syntax_trace": list(getattr(self, "last_ba44_syntax_trace", [])),
            "token_evidence_trace": copy.deepcopy(self.last_token_evidence_trace),
            "selected_surface_token_ids": [int(token) for token in chosen_ids],
            "selected_decoder_decision_token_ids": [
                int(ledger["decision"]["selected_token_id"])
                for ledger in self.last_token_evidence_trace
                if isinstance(ledger, dict)
                and isinstance(ledger.get("decision"), dict)
                and ledger["decision"].get("committed")
                and ledger["decision"].get("selected_token_id") is not None
            ],
            "last_selected_decoder_token_id": next((
                int(ledger["decision"]["selected_token_id"])
                for ledger in reversed(self.last_token_evidence_trace)
                if isinstance(ledger, dict)
                and isinstance(ledger.get("decision"), dict)
                and ledger["decision"].get("committed")
                and ledger["decision"].get("selected_token_id") is not None
            ), None),
            "last_reafferent_token_id": next((
                int(ledger["prefix"][-1])
                for ledger in reversed(self.last_token_evidence_trace)
                if isinstance(ledger, dict) and ledger.get("prefix")
            ), None),
            "swr_consolidated_into_nmda_matrix": swr_consolidated,
            "cortical_fast_adaptation_release": fast_adaptation_release,
            "mesh_recovery": {
                "enabled": _mesh_recovery_extra_windows > 0,
                "executed": recovery_windows_used > 0,
                "extra_windows_per_silent_token_cap": int(_mesh_recovery_extra_windows),
                "extra_windows_used": recovery_windows_used,
                "extra_ticks_used": recovery_extra_ticks,
            },
            "online_dopamine_imprinted_tokens": imprinted,
            "vte_beams_evaluated": vte_logs,
            "selected_beam_idx": best_idx,
            "generation_route": "beam_decoder",
            "main_beam_entered": True,
            "main_beam_tokens": len(chosen_ids),
            "stopped_naturally_by_son_eos": beams_stopped[best_idx],
            "stopped_by_learned_eos": final_finish_reason == "learned_eos",
            "eos_selected": final_finish_reason == "learned_eos",
            "initial_segment_finish_reason": initial_finish_reason,
            "segment_finish_reasons": segment_finish_reasons,
            "generation_finish_reason": final_finish_reason,
            "generated_tokens_count": len(chosen_ids),
            "pure_weight_generated_response": response_text,
            "response_passport": passport,
            "stored_sentence_chains_in_class": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # САМОДОСТАТОЧНЫЙ КОНТРАКТ СОХРАНЕНИЯ И ЗАГРУЗКИ ЧЕКПОИНТА (ROUND-TRIP SAFE)
    # ------------------------------------------------------------------
    def export_checkpoint_payload(
        self,
        extra_metadata: Optional[Dict[str, object]] = None,
        use_fp16: bool = False,
        reuse_tensors: bool = False,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        """Build a validated checkpoint with one authoritative copy of each tensor.

        `reuse_tensors=True` — снимок ссылается на ЖИВЫЕ тензоры организма
        вместо их копий. `torch.save` пишет данные на диск синхронно, поэтому
        содержимое файла совпадает с состоянием организма на момент записи,
        а память под подготовку чекпоинта не тратится: полный клон снимка
        стоил 2.5 ГБ (замер 16.11: обучение упиралось в лимит RAM именно на
        этом шаге).
        """
        snapshot = self.export_runtime_state(reuse_tensors=reuse_tensors)
        saved_core = snapshot["core"]
        saved_dend = saved_core["dendritic_plateau_readout"]["attributes"]
        saved_vsa = saved_core["vsa_encoder"]["attributes"]
        saved_son = saved_core["son_column"]["attributes"]
        saved_pc_state = saved_core.get("pc_readout")
        saved_pc = saved_pc_state["attributes"] if isinstance(saved_pc_state, dict) else {}
        def optional_tensor(value):
            return value.half() if use_fp16 and isinstance(value, torch.Tensor) else value
        n_active = len(saved_dend["col_to_tok"])
        # Состояние химии живёт в chemistry.s (ChemState). Раньше читались
        # несуществующие атрибуты самой chemistry (da/ne/ach/sht/...) ⇒ в чекпоинт
        # писался ПУСТОЙ словарь, и нейромодуляция терялась при каждой загрузке:
        # модель всегда работала на значениях ChemState по умолчанию.
        chem_s = self.chemistry.s
        chemistry_state: Dict[str, float] = {
            k: float(getattr(chem_s, k))
            for k in ("da", "ne", "ach", "ht", "ox", "ado", "cort", "lactate",
                      "ecb", "no", "h2s", "zn", "mg")
            if hasattr(chem_s, k)
        }

        payload: Dict[str, object] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "tokenizer_sha256": self.tokenizer_sha256,
            "seed": self.seed,
            "total_neurons": self.moe_cortex.total_neurons + self.son_column.n_son,
            "stored_sentence_chains": 0,
            "total_pairs_trained": self.total_pairs_trained,
            "total_tokens_trained": self.total_tokens_trained,
            "readout_config": {key: saved_dend[key] for key in ("d_vec", "d_dend", "max_pos")},
            "col_to_tok": saved_dend["col_to_tok"],
            "tok_to_col": saved_dend["tok_to_col"],
            "w_ca3_episode_links": saved_dend["w_ca3_episode_links"],
            # The shield is owned by ReadoutRegulators; DendriticPlateauMatrixReadout
            # exposes it as a live property rather than a duplicated __dict__ field.
            "shield_state": saved_dend["_regulators"]["attributes"]["shield"],
            "bank_router_state": saved_dend["bank_router"],
            "router_residual_bound": saved_dend["router_residual_bound"],
            "vsa_encoder_state": {
                "micro_weights": saved_vsa["hashed_sdr"]["attributes"]["micro_weights"],
                "base_active_bins": saved_vsa["base_active_bins"], "w_proj": saved_vsa["w_proj"]},
            "moe_cortex_state": snapshot["moe_cortex"],
            "son_motor_state": {key: saved_son[key] for key in
                                ("w_basal_son", "w_apical_son", "w_rec_son", "v_son")},
            "chemistry_state": chemistry_state,
            "w_ba44_bridge": saved_core["ba44_syntax_bridge"]["attributes"]["w_ba44_bridge"],
            "son_w_basal": saved_son["w_basal_son"],
            "son_w_apical": saved_son["w_apical_son"],
            "w_stimulus_to_onset": optional_tensor(saved_core.get("w_stimulus_to_onset")),
            "w_readout": optional_tensor(saved_pc.get("w_readout")),
            "token_embed": optional_tensor(saved_pc.get("token_embed")),
            "conversational_state": self.dialogue_state.state_dict(),
            "spiking_language_state": snapshot["spiking_language_loop"],
            "language_memory_records": saved_core["language_memory_records"],
            "core_runtime_state": snapshot,
        }
        for key in ("pos_phase_vecs", "w_basal_branch", "w_apical_branch",
                    "w_episode_trace", "w_episode_trace_len", "w_swr_poles",
                    "w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience", "sdr_column_usage"):
            payload[key] = saved_dend[key]
        for key in ("w_dend_out", "w_core_dend_out", "w_swr_dend_out"):
            active = saved_dend[key][:, :n_active]
            payload[key] = active.half() if use_fp16 else active
        _merge_checkpoint_metadata(payload, extra_metadata)

        val_info = validate_self_contained_checkpoint(
            payload,
            expected_tokenizer_sha256=self.tokenizer_sha256,
            strict_schema=True,
        )
        return payload, val_info

    def save_self_contained_checkpoint(
        self,
        ckpt_path: Path,
        extra_metadata: Optional[Dict[str, object]] = None,
        use_fp16: bool = False,
        reuse_tensors: bool = True,
    ) -> Dict[str, object]:
        if int(getattr(self, "_evaluation_depth", 0)) > 0:
            raise RuntimeError("Checkpoint saving is forbidden during evaluation.")
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload, val_info = self.export_checkpoint_payload(extra_metadata, use_fp16,
                                                           reuse_tensors=reuse_tensors)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{ckpt_path.name}.", suffix=".tmp", dir=str(ckpt_path.parent))
        os.close(fd)
        tmp_ckpt = Path(tmp_name)
        try:
            torch.save(payload, str(tmp_ckpt))
            os.replace(tmp_ckpt, ckpt_path)
        finally:
            if tmp_ckpt.exists():
                tmp_ckpt.unlink()
        self.loaded_checkpoint_path = str(ckpt_path)
        return val_info

    def drop_legacy_shield_trace(self, payload: Dict[str, object]) -> Dict[str, object]:
        """Не материализовать legacy-трассу щита (см. модульную функцию)."""
        return drop_legacy_shield_trace(payload)

    def load_knowledge_pack(self, pack_path: Path,
                            strict_schema: bool = True, *,
                            transactional: bool = True,
                            mmap: bool = False,
                            adopt_checkpoint_tensors: bool = False) -> Dict[str, object]:
        """Load a compiled SLL knowledge pack after checking its live contract.

        The file remains a normal self-contained Ziwago checkpoint.  The extra
        contract pins the 16x1024 topology, 516-D SLL, role operators, unit
        projector columns, and the per-instance synapse policy before the
        existing rollback-safe checkpoint restore is entered.
        """
        require_quiescent_prediction_credit(self.spiking_language_loop, "knowledge pack restore")
        pack_path = Path(pack_path)
        if not pack_path.is_file():
            raise CheckpointCompatibilityError(f"Knowledge pack not found: {pack_path}")
        payload, mmap_used = _load_checkpoint_payload(pack_path, mmap=mmap)
        if not isinstance(payload, dict):
            raise CheckpointCompatibilityError("Knowledge pack must contain a checkpoint mapping")
        contract = payload.get("knowledge_pack_contract")
        if not isinstance(contract, dict) or contract.get("format") != "ziwago.knowledge-pack.v1":
            raise CheckpointCompatibilityError("Missing or unsupported knowledge-pack contract")
        live_columns = int(getattr(self.moe_cortex, "n_columns", -1))
        live_width = int(getattr(self.moe_cortex, "neurons_per_column", -1))
        topology = contract.get("topology")
        if (topology != {"columns": 16, "neurons_per_column": 1024}
                or live_columns != 16 or live_width != 1024):
            raise CheckpointCompatibilityError(
                "Knowledge pack requires a live 16x1024 cortical topology")
        loop = self.spiking_language_loop
        if int(contract.get("d_vsa", -1)) != 2048 or int(contract.get("d_features", -1)) != 516:
            raise CheckpointCompatibilityError("Knowledge pack has incompatible VSA/SLL dimensions")
        if int(getattr(loop, "d_features", -1)) != 516:
            raise CheckpointCompatibilityError("Live SLL is not the 516-D coincidence decoder")
        if contract.get("sll_architecture_id") != getattr(loop, "architecture_id", None):
            raise CheckpointCompatibilityError("Knowledge pack SLL architecture does not match the live loop")
        runtime_contract = contract.get("runtime_constraints")
        if (not isinstance(runtime_contract, dict)
                or runtime_contract.get("use_ngrams") is not False
                or runtime_contract.get("use_manual_domain_bias") is not False
                or runtime_contract.get("router_credit_enabled") is not False):
            raise CheckpointCompatibilityError("Knowledge pack runtime ablation contract is invalid")
        from ziwago.cognition.language.role_vsa import operator_sha256
        live_role_sha = operator_sha256()
        if contract.get("role_operator_sha256") != live_role_sha:
            raise CheckpointCompatibilityError(
                "Knowledge pack role-VSA operator SHA-256 does not match this source tree")

        # The v19 full runtime tree is the authority for restore, not its
        # outer compatibility aliases. Check both when separately supplied;
        # normal saves share the same state dictionaries and tensor owners.
        runtime = payload.get("core_runtime_state")
        outer_sll = payload.get("spiking_language_state")
        outer_moe = payload.get("moe_cortex_state")
        if isinstance(runtime, dict):
            sll_state = runtime.get("spiking_language_loop")
            moe_state = runtime.get("moe_cortex")
        else:
            sll_state, moe_state = outer_sll, outer_moe

        def check_projector(state):
            if (not isinstance(state, dict)
                    or state.get("architecture_id") != contract.get("sll_architecture_id")
                    or state.get("d_features") != 516):
                raise CheckpointCompatibilityError("Knowledge pack checkpoint SLL state contradicts its manifest")
            projector = state.get("w_projector")
            token_ids = state.get("token_ids")
            if (not isinstance(projector, torch.Tensor) or projector.ndim != 2
                    or not projector.is_floating_point()
                    or projector.shape[0] != 516 or not isinstance(token_ids, list)
                    or projector.shape[1] != len(token_ids) or not bool(torch.isfinite(projector).all())):
                raise CheckpointCompatibilityError("Knowledge pack contains an invalid SLL projector/vocabulary")
            norms = projector.float().norm(dim=0)
            # Do not silently classify a tiny but nonzero column as empty.
            nonzero = norms[projector.ne(0).any(dim=0)]
            if nonzero.numel() and not bool(torch.isclose(
                    nonzero, torch.ones_like(nonzero), rtol=2e-4, atol=2e-5).all()):
                raise CheckpointCompatibilityError("Knowledge-pack projector columns are not L2-normalized")
            return projector, token_ids, int(nonzero.numel())

        projector, token_ids, projector_nonzero_columns = check_projector(sll_state)
        if outer_sll is not sll_state:
            outer_projector, outer_ids, _ = check_projector(outer_sll)
            if (outer_ids != token_ids or
                    not _runtime_tensor_bytes_equal(outer_projector, projector)):
                raise CheckpointCompatibilityError(
                    "Knowledge pack outer and authoritative SLL weights/vocabulary disagree")
            del outer_projector, outer_ids

        def check_policies(state):
            tree = state.get("state") if isinstance(state, dict) else None
            attributes = tree.get("attributes") if isinstance(tree, dict) else None
            columns = attributes.get("columns") if isinstance(attributes, dict) else None
            if not isinstance(columns, list) or len(columns) != 16:
                raise CheckpointCompatibilityError("Knowledge pack does not contain 16 complete cortical columns")
            if isinstance(runtime, dict) and state is moe_state:
                if (attributes.get("n_columns") != live_columns or
                        attributes.get("neurons_per_column") != live_width):
                    raise CheckpointCompatibilityError(
                        "Knowledge pack authoritative cortical topology contradicts its manifest")
            for column in columns:
                col_attrs = column.get("attributes") if isinstance(column, dict) else None
                if not isinstance(col_attrs, dict):
                    raise CheckpointCompatibilityError("Knowledge pack has malformed cortical-column state")
                for name in ("w_ff", "w_fb", "w_rec"):
                    synapse = col_attrs.get(name)
                    syn_attrs = synapse.get("attributes") if isinstance(synapse, dict) else None
                    if (not isinstance(syn_attrs, dict)
                            or syn_attrs.get("eligibility_threshold") != 0.15
                            or syn_attrs.get("hetero_ltd_suppress_inactive_pre") is not True):
                        raise CheckpointCompatibilityError(
                            f"Knowledge pack has incompatible {name} learning policy")
            return len(columns) * 3

        checked_synapses = check_policies(moe_state)
        if outer_moe is not moe_state:
            check_policies(outer_moe)
        val_info = self.load_self_contained_checkpoint(
            pack_path, strict_schema=strict_schema, preloaded_payload=payload,
            mmap=mmap_used, transactional=transactional,
            adopt_checkpoint_tensors=adopt_checkpoint_tensors)
        # These fields are live-run policy. Keep them OFF after a checkpoint
        # restore without changing USSynapseCfg or its global defaults.
        self.use_ngrams = False
        self.moe_cortex.use_manual_domain_bias = False
        self.spiking_language_loop.router_credit_enabled = False
        result = {**val_info, "knowledge_pack_loaded": True,
                "role_operator_sha256": live_role_sha,
                "base_checkpoint_sha256": contract.get("base_checkpoint_sha256"),
                "feature_data_sha256": contract.get("feature_data_sha256"),
                "columns": live_columns, "neurons_per_column": live_width,
                "sll_d_features": int(loop.d_features),
                "synapse_instances_checked": checked_synapses,
                "projector_nonzero_columns": projector_nonzero_columns,
                "checkpoint_mmap_used": bool(mmap_used)}
        # All live owners have received their state. Drop every local view of
        # mapped storage before any 16x1024 forward can allocate its activations.
        # Aliases to the authoritative and compatibility trees are local.
        # Release all before a large native forward.
        del projector, token_ids, sll_state, moe_state, outer_sll, outer_moe, runtime, payload
        gc.collect()
        return result

    @contextmanager
    def freeze_internal_warmup(self):
        """Temporarily allow Mesh/apical-gate adaptation under live physiology.

        During this context the SLL projector, encoder/router, and all column
        synaptic/basal-dendritic learners are frozen.  The existing SLL credit
        path may update the recurrent Mesh junctions and each column's
        ``DendriticTree.w_apical_gate``.  Normal forward chemistry and the
        astrocyte-controlled Ca threshold continue to run; this context does
        not invent or retune physiological constants.
        """
        if int(getattr(self, "_evaluation_depth", 0)) > 0:
            raise RuntimeError("Internal warmup is forbidden inside evaluation_context")
        if bool(getattr(self, "_knowledge_pack_warmup_active", False)):
            raise RuntimeError("Internal warmup context cannot be nested")
        loop = self.spiking_language_loop
        loop_flags = {
            "representation_updates_enabled": getattr(loop, "representation_updates_enabled", True),
            "mesh_synapse_updates_enabled": getattr(loop, "mesh_synapse_updates_enabled", True),
            "projector_updates_enabled": getattr(loop, "projector_updates_enabled", True),
            "freeze_vocab_growth": getattr(loop, "freeze_vocab_growth", False),
            "router_credit_enabled": getattr(loop, "router_credit_enabled", False),
        }
        columns = list(getattr(self.moe_cortex, "columns", ()))
        column_flags = [(column, bool(getattr(column, "freeze_internal_warmup", False)))
                        for column in columns]
        synapse_flags = []
        for column in columns:
            for synapse in (column.w_ff, column.w_fb, column.w_rec):
                synapse_flags.append((synapse, bool(getattr(synapse, "learning_enabled", True))))
        loop.representation_updates_enabled = False
        loop.mesh_synapse_updates_enabled = True
        loop.projector_updates_enabled = False
        loop.freeze_vocab_growth = True
        loop.router_credit_enabled = False
        for column, _old in column_flags:
            column.freeze_internal_warmup = True
        for synapse, _old in synapse_flags:
            synapse.learning_enabled = False
        marker_present = hasattr(self, "_knowledge_pack_warmup_active")
        previous_marker = getattr(self, "_knowledge_pack_warmup_active", None)
        self._knowledge_pack_warmup_active = True
        receipt = {
            "mode": "freeze_internal_warmup",
            "allowed_learning_receivers": ["synaptic_mesh", "dendrite.w_apical_gate"],
            "frozen_receivers": ["SLL.w_projector", "SLL encoders/router",
                                 "column w_ff/w_fb/w_rec", "column PV/SST weights",
                                 "dendrite.w_syn/alpha"],
            "live_threshold_path": "existing astrocyte theta_ca_shift; no new constants",
            "started": True,
        }
        try:
            yield receipt
        finally:
            for synapse, old in synapse_flags:
                synapse.learning_enabled = old
            for column, old in column_flags:
                column.freeze_internal_warmup = old
            for name, old in loop_flags.items():
                setattr(loop, name, old)
            if marker_present:
                self._knowledge_pack_warmup_active = previous_marker
            else:
                del self._knowledge_pack_warmup_active
            receipt["started"] = False
            receipt["closed"] = True

    def apply_restore_migrations(self) -> Dict[str, object]:
        """МИГРАЦИИ ПОСЛЕ ВОССТАНОВЛЕНИЯ (единая точка).

        Восстановление ставит только те поля, что были в снимке. Всё новое,
        добавленное в живые объекты после этого чекпоинта, в снимке отсутствует
        — и модель падала на каждом шаге (три разные поломки подряд):
          * `astrocyte` у колонок (трек O, 14.11) → AttributeError;
          * `ach=11.56` в химии кандидата v19 при номинальном ~0.4 → валидатор
            action-контекста: «ach must be in [0.0, 2.0]»;
          * новые поля регуляторов в ридеуте.

        Здесь все такие разрывы закрываются ОДИН раз и ОТЧЁТНО пишутся в
        `restore_migrations`: миграция должна быть видна, а не «тихой».
        """
        # Existing calibration is immutable evidence. Reject corrupt
        # channels before unrelated legacy migrations mutate other owners;
        # absence alone is admitted for the documented backfill below.
        _validated_neuromod_reference(
            getattr(self, "_neuromod_reference", None), allow_missing=True)
        report: Dict[str, object] = {}
        metabolic_gate_migrations = self.moe_cortex.migrate_metabolic_down_phase_config()
        if metabolic_gate_migrations:
            report["metabolic_down_phase_gate"] = {
                "enabled_columns": metabolic_gate_migrations,
                "reason": "legacy reset overwrote the stable MoE gate configuration",
                "weights_changed": False,
            }
        # Older runtime snapshots predate the availability bit and may carry a
        # numeric apical-error proxy. Treat it as unknown rather than allowing a
        # proxy to enter current-generation reflection as measured evidence.
        apical_availability_migrations = []
        somatic_availability_migrations = []
        for col_idx, col in enumerate(getattr(getattr(self, "moe_cortex", None), "columns", ())):
            dendrite = getattr(col, "dendrite", None)
            if dendrite is not None and not hasattr(dendrite, "last_apical_fep_error_available"):
                dendrite.last_apical_fep_error = 0.0
                dendrite.last_apical_fep_error_available = False
                apical_availability_migrations.append(col_idx)
            if dendrite is not None and not hasattr(dendrite, "last_somatic_fep_error_available"):
                dendrite.last_somatic_fep_error = 0.0
                dendrite.last_somatic_fep_error_available = False
                somatic_availability_migrations.append(col_idx)
        if apical_availability_migrations:
            report["dendrite_apical_error_availability"] = {
                "initialized_columns": apical_availability_migrations,
                "available": False,
                "reason": "legacy snapshots do not distinguish measured apical error from proxy telemetry",
            }
        if somatic_availability_migrations:
            report["dendrite_somatic_error_availability"] = {
                "initialized_columns": somatic_availability_migrations,
                "available": False,
                "reason": "legacy snapshots do not distinguish a current somatic error from a stale training diagnostic",
            }
        life = getattr(self, "life", None)
        integrated_state_migrations = {}
        if life is not None:
            zone_count = int(getattr(life, "n_zones", len(self.moe_cortex.columns)))
            if zone_count != len(self.moe_cortex.columns):
                raise ValueError("restored IntegratedOrganism zone count does not match cortex")
            trn = getattr(life, "trn", None)
            if trn is not None and int(getattr(trn, "l6_dc_semantics_version", 1)) < 2:
                previous_l6_dc_norm = float(trn.l6_dc.norm())
                trn.l6_dc = torch.zeros_like(trn.act)
                trn.l6_dc_semantics_version = 2
                integrated_state_migrations["trn_l6_dc_source_semantics"] = {
                    "from_version": 1,
                    "to_version": 2,
                    "previous_norm": previous_l6_dc_norm,
                    "reset_to": "zero_l6_baseline",
                    "reason": "legacy l6_dc mixed sensory and L6 sources; v2 tracks L6 only",
                    "weights_changed": False,
                }
            calcium_by_zone = getattr(life, "previous_ca_by_zone", None)
            if (not isinstance(calcium_by_zone, torch.Tensor)
                    or tuple(calcium_by_zone.shape) != (zone_count,)):
                legacy_ca = float(getattr(life, "previous_ca", 0.0))
                if not math.isfinite(legacy_ca) or legacy_ca < 0.0:
                    raise ValueError("legacy integrated previous_ca must be finite and nonnegative")
                life.previous_ca_by_zone = torch.full(
                    (zone_count,), legacy_ca, dtype=torch.float64)
                integrated_state_migrations["previous_ca_by_zone"] = {
                    "source": "legacy_global_previous_ca",
                    "initialized_zones": zone_count,
                    "weights_changed": False,
                }
            else:
                life.previous_ca_by_zone = calcium_by_zone.detach().to(
                    device="cpu", dtype=torch.float64).clone()
                if (not bool(torch.isfinite(life.previous_ca_by_zone).all())
                        or bool((life.previous_ca_by_zone < 0.0).any())):
                    raise ValueError("restored previous_ca_by_zone must be finite and nonnegative")
            source_tick = getattr(life, "previous_load_tick", None)
            if (not isinstance(source_tick, int) or isinstance(source_tick, bool)
                    or source_tick < 0):
                life.previous_load_tick = int(self.chemistry.tick)
                integrated_state_migrations["previous_load_tick"] = {
                    "source": "restored_chemistry_tick",
                    "tick": life.previous_load_tick,
                    "reason": "legacy snapshots do not retain pending-load provenance",
                }
        if integrated_state_migrations:
            report["integrated_metabolic_observation"] = integrated_state_migrations
        life_cfg = getattr(life, "cfg", None)
        old_action_budget = getattr(life_cfg, "decision_budget_ms", None)
        if isinstance(old_action_budget, int) and old_action_budget < 64:
            life_cfg.decision_budget_ms = 64
            report["action_decision_budget"] = {
                "from_ms": old_action_budget,
                "to_ms": 64,
                "reason": "A 16 ms default exhausted before DDM commitment on the measured live path; 64 ms commits within 33 ms.",
                "weights_changed": False,
            }
        chem_report = self.chemistry.normalize_restored_state()
        if chem_report:
            report["chemistry_state"] = chem_report
        hippo = getattr(life, "hippo", None)
        episodic = getattr(hippo, "episodic", None)
        repair_links = getattr(episodic, "repair_language_episode_dht_links", None)
        if callable(repair_links):
            link_report = repair_links()
            if (int(link_report.get("linked_to_existing_dht", 0))
                    or int(link_report.get("new_dht_entries", 0))
                    or int(link_report.get("unlinked_remaining", 0))
                    or int(link_report.get("legacy_context_unavailable", 0))):
                report["language_episode_dht_links"] = link_report
        if "chemistry_actuation_enabled" not in vars(self):
            self.chemistry_actuation_enabled = True
            report["chemistry_actuation_policy"] = {
                "enabled": True,
                "source": "legacy_checkpoint_runtime_default",
                "weights_changed": False,
            }
        if not hasattr(self, "last_token_evidence_trace"):
            self.last_token_evidence_trace = []
        if not isinstance(getattr(self, "last_chemistry_actuation", None), dict):
            self.last_chemistry_actuation = {"enabled": bool(
                getattr(self, "neuromodulation_enabled", False)), "status": "restored_default"}
            report["chemistry_actuation_telemetry"] = {
                "initialized": True, "source": "runtime_default", "weights_changed": False,
            }
        # P0 R1 settings and the central firing-rate target must survive old
        # instance snapshots. Materialize missing fields and migrate only known
        # legacy defaults; custom in-band targets remain intact.
        neuron_defaults = USNeuronCfg()
        neuron_fields = (
            "target_spike_rate", "theta_homeostasis_gain", "theta_homeostasis_limit",
            "theta_homeostasis_tau_ms", "background_poisson_hz",
            "background_event_conductance",
        )
        migrated_neuron_configs = []
        target_rate_migrations = []
        for column_index, column in enumerate(getattr(self.moe_cortex, "columns", [])):
            pyr = getattr(column, "pyr", None)
            neuron_cfg = getattr(pyr, "cfg", None)
            if neuron_cfg is None or not hasattr(neuron_cfg, "__dict__"):
                continue
            instance_fields = vars(neuron_cfg)
            restored_fields = {}
            for field_name in neuron_fields:
                if field_name not in instance_fields:
                    value = getattr(neuron_defaults, field_name)
                    setattr(neuron_cfg, field_name, value)
                    restored_fields[field_name] = value
            old_rate = getattr(neuron_cfg, "target_spike_rate", None)
            try:
                old_rate_value = float(old_rate)
            except (TypeError, ValueError):
                old_rate_value = float("nan")
            if math.isfinite(old_rate_value):
                new_rate = (neuron_defaults.target_spike_rate
                            if math.isclose(old_rate_value, 0.06, abs_tol=1e-9)
                            or math.isclose(old_rate_value, 0.08, abs_tol=1e-9)
                            else min(0.05, max(0.01, old_rate_value)))
                if not math.isclose(old_rate_value, new_rate, abs_tol=1e-9):
                    neuron_cfg.target_spike_rate = float(new_rate)
                    target_rate_migrations.append({
                        "owner": "USNeuronCfg", "column": column_index,
                        "from": old_rate_value, "to": float(new_rate),
                        "reason": "P0 firing target must be in [0.01, 0.05]",
                    })
            if restored_fields:
                migrated_neuron_configs.append({
                    "column": column_index,
                    "fields": restored_fields,
                })
        if migrated_neuron_configs:
            report["cortical_neuron_config"] = {
                "columns": migrated_neuron_configs,
                "source": "current_USNeuronCfg_defaults",
                "reason": "legacy checkpoint instance lacks P0 R1 neuron settings",
                "weights_changed": False,
            }
        homeostatic_controller = getattr(life, "homeostatic", None)
        homeostasis_cfg = getattr(homeostatic_controller, "cfg", None)
        if homeostasis_cfg is not None and hasattr(homeostasis_cfg, "__dict__"):
            cfg_fields = vars(homeostasis_cfg)
            if "target_spike_rate" not in cfg_fields:
                legacy_ip_target = cfg_fields.get("ip_target")
                try:
                    legacy_ip_target = float(legacy_ip_target)
                except (TypeError, ValueError):
                    legacy_ip_target = float("nan")
                if math.isfinite(legacy_ip_target) and 0.01 <= legacy_ip_target <= 0.05:
                    target = legacy_ip_target
                else:
                    target = float(neuron_defaults.target_spike_rate)
                setattr(homeostasis_cfg, "target_spike_rate", target)
                target_rate_migrations.append({
                    "owner": "HomeostasisCfg", "from": cfg_fields.get("ip_target"),
                    "to": target,
                    "reason": "single shared target replaces the legacy controller IP target",
                })
            else:
                old_rate = float(getattr(homeostasis_cfg, "target_spike_rate"))
                new_rate = (neuron_defaults.target_spike_rate
                            if math.isclose(old_rate, 0.06, abs_tol=1e-9)
                            or math.isclose(old_rate, 0.08, abs_tol=1e-9)
                            else min(0.05, max(0.01, old_rate)))
                if not math.isclose(old_rate, new_rate, abs_tol=1e-9):
                    homeostasis_cfg.target_spike_rate = float(new_rate)
                    target_rate_migrations.append({
                        "owner": "HomeostasisCfg", "from": old_rate, "to": float(new_rate),
                        "reason": "P0 firing target must be in [0.01, 0.05]",
                    })
        if target_rate_migrations:
            report["firing_target"] = {
                "updates": target_rate_migrations,
                "target_rate": float(neuron_defaults.target_spike_rate),
                "weights_changed": False,
            }

        # Materialize fields added to the homeostasis timing/config contract
        # after older runtime snapshots were written. Class-level dataclass
        # defaults can make getattr() appear to work; vars() is the reliable
        # test for whether the restored instance actually carried the field.
        homeostasis_cfg_migrations = {}
        if homeostasis_cfg is not None and hasattr(homeostasis_cfg, "__dict__"):
            current_fields = vars(homeostasis_cfg)
            defaults = HomeostasisCfg()
            for field_name in (
                "regulation_reference_dt_ms", "sigma_control_smoothing",
                "u_syn_depression_factor", "u_syn_potentiation_rate",
                "pv_in_depression_factor", "pv_in_potentiation_factor",
                "pv_in_min", "pv_in_max", "sigma_scaling_depression_factor",
                "sigma_scaling_potentiation_factor", "met_gain_depression_factor",
                "met_gain_potentiation_factor", "met_gain_min", "met_gain_max",
                "healthy_rate_band", "target_match_abs_tol",
            ):
                if field_name not in current_fields:
                    value = getattr(defaults, field_name)
                    setattr(homeostasis_cfg, field_name, value)
                    homeostasis_cfg_migrations[field_name] = value

        integration_cfg_migrations = {}
        if life_cfg is not None and hasattr(life_cfg, "__dict__"):
            current_fields = vars(life_cfg)
            if "homeostasis_interval_ms" not in current_fields:
                from ziwago.organism.integrated import IntegrationConfig
                interval_ms = int(IntegrationConfig().homeostasis_interval_ms)
                setattr(life_cfg, "homeostasis_interval_ms", interval_ms)
                integration_cfg_migrations["homeostasis_interval_ms"] = interval_ms
        if homeostasis_cfg_migrations or integration_cfg_migrations:
            report["homeostasis_timing_config"] = {
                "controller_fields": homeostasis_cfg_migrations,
                "integration_fields": integration_cfg_migrations,
                "weights_changed": False,
                "reason": "materialized current timing defaults for legacy runtime snapshots",
            }

        # The old 0.9999 decay removed about half of w_slow before the first
        # 6,400-token homeostatic scaling interval. Align the known legacy
        # default with the bounded slow-scaling cadence; preserve custom values.
        synapse_defaults = USSynapseCfg()
        synaptic_decay_migrations = []
        seen_synapse_cfgs = set()
        for column_index, column in enumerate(getattr(self.moe_cortex, "columns", [])):
            for synapse_name in ("w_ff", "w_fb", "w_rec"):
                synapse = getattr(column, synapse_name, None)
                synapse_cfg = getattr(synapse, "cfg", None)
                if synapse_cfg is None or id(synapse_cfg) in seen_synapse_cfgs:
                    continue
                seen_synapse_cfgs.add(id(synapse_cfg))
                cfg_fields = vars(synapse_cfg) if hasattr(synapse_cfg, "__dict__") else {}
                if "decay" not in cfg_fields:
                    synapse_cfg.decay = float(synapse_defaults.decay)
                    synaptic_decay_migrations.append({
                        "column": column_index, "synapse": synapse_name,
                        "from": None, "to": float(synapse_defaults.decay),
                        "reason": "materialized current default for legacy synapse config",
                    })
                    continue
                try:
                    old_decay = float(synapse_cfg.decay)
                except (TypeError, ValueError):
                    old_decay = float("nan")
                if math.isclose(old_decay, 0.9999, abs_tol=1e-10):
                    synapse_cfg.decay = float(synapse_defaults.decay)
                    synaptic_decay_migrations.append({
                        "column": column_index, "synapse": synapse_name,
                        "from": old_decay, "to": float(synapse_defaults.decay),
                        "reason": "legacy decay half-life was shorter than the first homeostatic scaling interval",
                    })
        if synaptic_decay_migrations:
            report["synaptic_decay_policy"] = {
                "updates": synaptic_decay_migrations,
                "homeostasis_interval_controller_ticks": int(getattr(
                    getattr(getattr(getattr(self, "life", None), "homeostatic", None),
                            "cfg", None), "wnorm_every", 200)),
                "weights_changed": False,
            }

        # Legacy synapse matrices used mixed signs despite a configured E/I
        # polarity. Project in row chunks (no full-size copy), report actual
        # changed entries, and retarget row norms only after a real projection.
        synapse_migrations = []
        for column_index, column in enumerate(getattr(self.moe_cortex, "columns", [])):
            for synapse_name in ("w_ff", "w_fb", "w_rec"):
                synapse = getattr(column, synapse_name, None)
                if synapse is None or not all(hasattr(synapse, name) for name in
                                              ("_slow_weight_bounds", "_fast_weight_bounds")):
                    continue
                mask = getattr(synapse, "mask", None)
                matrix_reports = {}
                weights_changed = False
                state_changed = False

                def project_matrix(field_name: str, bounds: Tuple[float, float]) -> int:
                    nonlocal weights_changed, state_changed
                    value = getattr(synapse, field_name, None)
                    if not isinstance(value, torch.Tensor) or value.dim() != 2:
                        return 0
                    low, high = float(bounds[0]), float(bounds[1])
                    changed = 0
                    row_chunk = 256
                    for row_start in range(0, int(value.shape[0]), row_chunk):
                        row_end = min(int(value.shape[0]), row_start + row_chunk)
                        block = value[row_start:row_end]
                        invalid = (~torch.isfinite(block)) | (block < low) | (block > high)
                        mask_block = None
                        if isinstance(mask, torch.Tensor) and tuple(mask.shape) == tuple(value.shape):
                            mask_block = mask[row_start:row_end].to(device=block.device, dtype=torch.bool)
                            invalid = invalid | ((~mask_block) & (block != 0.0))
                        count = int(invalid.sum().item())
                        if count:
                            changed += count
                            block.copy_(torch.nan_to_num(block, nan=0.0, posinf=high, neginf=low))
                            block.clamp_(low, high)
                            if mask_block is not None:
                                block.mul_(mask_block)
                    if changed:
                        matrix_reports[field_name] = {"changed_entries": changed,
                                                      "bounds": [low, high]}
                        state_changed = True
                        if field_name in ("w_slow", "w_fast"):
                            weights_changed = True
                    return changed

                changed_slow = project_matrix("w_slow", synapse._slow_weight_bounds())
                project_matrix("w_fast", synapse._fast_weight_bounds())
                project_matrix("si_w_anchor", synapse._slow_weight_bounds())
                project_matrix("w_epoch0_snapshot", synapse._slow_weight_bounds())
                target_row_norm = getattr(synapse, "target_row_norm", None)
                target_invalid = (not isinstance(target_row_norm, torch.Tensor)
                                  or tuple(target_row_norm.shape) !=
                                  (int(synapse.n_post), 1))
                if changed_slow or target_invalid:
                    synapse.target_row_norm = synapse.w_slow.norm(
                        dim=1, keepdim=True).clamp(min=0.25)
                    state_changed = True
                    matrix_reports["target_row_norm"] = {
                        "recomputed": True,
                        "reason": "legacy polarity projection" if changed_slow else "missing_or_invalid",
                    }
                if matrix_reports:
                    synapse_migrations.append({
                        "column": column_index, "synapse": synapse_name,
                        "matrices": matrix_reports,
                        "weights_changed": weights_changed,
                        "state_changed": state_changed,
                    })
        if synapse_migrations:
            report["synaptic_polarity"] = {
                "synapses": synapse_migrations,
                "weights_changed": any(row["weights_changed"] for row in synapse_migrations),
                "source": "configured_sign_bounds_and_structural_mask",
            }

        pathology_migrations = []
        for column_index, column in enumerate(getattr(self.moe_cortex, "columns", [])):
            ensure = getattr(column, "_ensure_pathology_state", None)
            if not callable(ensure):
                continue
            state_before = getattr(column, "pathology_state", None)
            cfg_before = getattr(column, "pathology_cfg", None)
            report_before = getattr(column, "last_pathology_report", None)
            restore_status_before = getattr(column, "pathology_state_restore_status", None)
            state_missing = not isinstance(state_before, dict) or state_before.get("schema_version") != 2
            state_schema_v1 = isinstance(state_before, dict) and state_before.get("schema_version") == 1
            cfg_missing = cfg_before is None
            telemetry_missing = not isinstance(report_before, dict)
            restore_status_missing = not isinstance(restore_status_before, str)
            if state_missing or cfg_missing or telemetry_missing or restore_status_missing:
                ensure()
                pathology_migrations.append({
                    "column": column_index,
                    "state_initialized": state_missing and not state_schema_v1,
                    "state_schema_v1_migrated": state_schema_v1,
                    "config_initialized": cfg_missing,
                    "telemetry_initialized": telemetry_missing,
                    "restore_status_initialized": restore_status_missing,
                    "restore_status": getattr(column, "pathology_state_restore_status", "unknown"),
                })
        if pathology_migrations:
            report["pathology_detector_state"] = {
                "columns": pathology_migrations,
                "source": "current_PathologyCfg_and_column_state_schema_v1",
                "weights_changed": False,
            }
        raw_gains = self._raw_neuromod_gains()
        reference = getattr(self, "_neuromod_reference", None)
        if not isinstance(reference, dict):
            reference = {}
        missing_reference = sorted(set(raw_gains) - set(reference))
        if missing_reference:
            for key in missing_reference:
                reference[key] = raw_gains[key]
            report["neuromod_reference"] = {
                "initialized_channels": missing_reference,
                "source": "restored_current_chemistry_state",
                "weights_changed": False,
            }
        self._neuromod_reference = reference
        loop = getattr(self, "spiking_language_loop", None)
        if loop is not None and hasattr(loop, "_ensure_activity_telemetry"):
            if loop._ensure_activity_telemetry():
                report["spiking_feature_telemetry"] = {
                    "initialized": True,
                    "source": "runtime_default_for_legacy_checkpoint",
                    "weights_changed": False,
                    "fields": ["last_raw_spike_norm",
                               "last_feature_norm", "activity_counters"],
                }
        # ЧАСЫ: владелец такта — биологический драйвер (химия). В снимке v19
        # драйвера не было, поэтому часы коры и химии в нём не синхронизированы:
        # после восстановления контракт «+1 за такт» падал
        # (`context=1 != cortex=12`). Приводим кору к часам владельца.
        chem_tick = int(getattr(self.chemistry, "tick", 0))
        cortex_tick = int(getattr(self.moe_cortex, "global_clock_tick", chem_tick))
        if cortex_tick != chem_tick:
            self.moe_cortex.global_clock_tick = chem_tick
            report["clock_sync"] = {"cortex_tick_before": cortex_tick,
                                    "cortex_tick_after": chem_tick,
                                    "owner": "chemistry.tick"}
        completed = 0
        astrocyte_state_migrations = []
        reconciled_astrocytic_stp_gains = []
        migrated_theta_baselines = []
        for column_index, column in enumerate(getattr(self.moe_cortex, "columns", [])):
            ensure_astrocyte = getattr(column, "_ensure_astrocyte", None)
            if not callable(ensure_astrocyte):
                continue
            if not hasattr(column, "astrocyte"):
                completed += 1
            astrocyte = ensure_astrocyte()
            migrate_astrocyte = getattr(astrocyte, "migrate_restored_state", None)
            changes = migrate_astrocyte() if callable(migrate_astrocyte) else {}
            if changes:
                astrocyte_state_migrations.append({"column": column_index, "fields": changes})
            gate = astrocyte.current_gate()
            expected_stp_gain = (float(gate.detach().float().mean().item())
                                 if isinstance(gate, torch.Tensor) else float(gate))
            if not math.isfinite(expected_stp_gain):
                raise ValueError(
                    f"column {column_index} restored an invalid astrocytic STP gain")
            synapses = [getattr(column, name, None) for name in ("w_ff", "w_fb", "w_rec")]
            for synapse_name, synapse in zip(("w_ff", "w_fb", "w_rec"), synapses):
                if synapse is None or not callable(getattr(synapse, "set_stp_gain", None)):
                    continue
                previous_gain = float(getattr(synapse, "stp_gain", 1.0))
                if not math.isfinite(previous_gain) or not math.isclose(
                        previous_gain, expected_stp_gain, rel_tol=0.0, abs_tol=1e-6):
                    synapse.set_stp_gain(expected_stp_gain)
                    reconciled_astrocytic_stp_gains.append({
                        "column": column_index,
                        "synapse": synapse_name,
                        "previous": previous_gain,
                        "restored_calcium_gain": expected_stp_gain,
                    })
        reconciled_theta_thresholds = []
        for column_index, column in enumerate(getattr(self.moe_cortex, "columns", [])):
            dendrite = getattr(column, "dendrite", None)
            if dendrite is not None and not hasattr(dendrite, "theta_ca_base"):
                dendrite.theta_ca_base = float(dendrite.theta_ca)
                migrated_theta_baselines.append(column_index)
            if dendrite is not None:
                astrocyte = column._ensure_astrocyte() if hasattr(column, "_ensure_astrocyte") else None
                shift = float(astrocyte.theta_ca_shift()) if astrocyte is not None else 0.0
                expected_theta = float(dendrite.theta_ca_base) + shift
                if not math.isclose(float(dendrite.theta_ca), expected_theta,
                                    rel_tol=0.0, abs_tol=1e-6):
                    previous_theta = float(dendrite.theta_ca)
                    dendrite.apply_theta_ca_shift(shift)
                    reconciled_theta_thresholds.append({
                        "column": column_index,
                        "previous": previous_theta,
                        "baseline": float(dendrite.theta_ca_base),
                        "restored_shift": shift,
                        "current": float(dendrite.theta_ca),
                    })
        if completed:
            report["columns_completed"] = completed
        if astrocyte_state_migrations:
            report["astrocyte_state"] = {
                "columns": astrocyte_state_migrations,
                "weights_changed": False,
                "reason": "materialized calcium integration parameters missing from legacy snapshots",
            }
        if reconciled_astrocytic_stp_gains:
            report["astrocytic_stp_gain_reconciled"] = {
                "synapses": reconciled_astrocytic_stp_gains,
                "weights_changed": False,
                "transient_state_changed": True,
                "source": "restored_astrocyte_calcium_and_current_gate_formula",
            }
        if migrated_theta_baselines:
            report["dendrite_theta_ca_baseline"] = {
                "columns": migrated_theta_baselines,
                "source": "restored_theta_ca",
                "reason": "legacy checkpoints lack an unmodulated threshold baseline",
            }
        if reconciled_theta_thresholds:
            report["dendrite_theta_ca_reconciled"] = reconciled_theta_thresholds
        life = getattr(self, "life", None)
        if life is not None:
            if not hasattr(life, "pfc_feedback"):
                life.pfc_feedback = torch.zeros(int(life.ho.n_in))
                report["pfc_feedback_state"] = {
                    "initialized": True,
                    "shape": [int(life.ho.n_in)],
                    "source": "no_legacy_zone_addressed_pfc_trace",
                    "reason": "legacy pooled deep feedback cannot be migrated as a PFC-specific event",
                    "weights_changed": False,
                }
                intero = getattr(life, "intero", None)
                old_projection = getattr(intero, "w_pfc_to_insula", None)
                if isinstance(old_projection, torch.Tensor):
                    intero.w_pfc_to_insula = None
                    report["intero_pfc_projection"] = {
                        "reset": True,
                        "previous_shape": list(old_projection.shape),
                        "reason": "legacy projection was trained on pooled all-expert feedback; the source is now PFC-addressed",
                        "weights_changed": True,
                    }
            spatial_report = life.validate_spatial_contract(self)
            report["spatial_contract"] = spatial_report
        self.restore_migrations = report
        return report

    def load_self_contained_checkpoint(
        self,
        ckpt_path: Path,
        strict_schema: bool = True,
        preloaded_payload: Optional[Dict[str, object]] = None,
        mmap: bool = False,
        progress_callback=None,
        transactional: bool = True,
        adopt_checkpoint_tensors: bool = False,
        trusted_sha256: Optional[str] = None,
        vsa_state_override: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Validate and restore a checkpoint as one rollback-safe operation."""
        require_quiescent_prediction_credit(self.spiking_language_loop, "checkpoint restore")
        if int(getattr(self, "_evaluation_depth", 0)) > 0:
            raise RuntimeError("Checkpoint loading is forbidden during evaluation.")
        ckpt_path = Path(ckpt_path)
        mmap_used = False
        if preloaded_payload is None:
            if not ckpt_path.exists():
                raise CheckpointCompatibilityError(f"Checkpoint file not found: {ckpt_path}")
            raw_payload, mmap_used = _load_checkpoint_payload(ckpt_path, mmap=mmap)
        else:
            raw_payload = preloaded_payload
            mmap_used = bool(mmap)
        # mmap selects how source storage is read; only the explicit adoption
        # option may leave a live owner backed by that mapping.  By default we
        # copy checkpoint bytes into ordinary organism-owned buffers so later
        # forward mutations cannot touch mmap pages.
        mmap_backed = bool(adopt_checkpoint_tensors)
        if trusted_sha256 is not None:
            actual_sha256 = _sha256_checkpoint_file(ckpt_path)
            if actual_sha256.lower() != str(trusted_sha256).lower():
                raise CheckpointCompatibilityError(
                    "Checkpoint bytes do not match the explicitly trusted SHA-256")
        if callable(progress_callback):
            progress_callback("payload_ready")
        payload = _clone_checkpoint_containers(raw_payload)
        if vsa_state_override is not None:
            if not isinstance(payload.get("vsa_encoder_state"), dict):
                raise CheckpointCompatibilityError(
                    "VSA sidecar override requires a legacy top-level VSA state")
            payload["vsa_encoder_state"] = vsa_state_override
        # Keep the torch.load owner alive through every mmap-backed copy.
        # On Windows, retaining only the shallow-cloned tensor references can
        # invalidate the mapping when the top-level payload is collected.
        # A pinned SHA may avoid duplicate work below, never the canonical
        # schema/tokenizer/finite-value validation of checkpoint contents.
        validation_info = validate_self_contained_checkpoint(
            payload,
            expected_tokenizer_sha256=self.tokenizer_sha256,
            strict_schema=strict_schema,
        )
        if callable(progress_callback):
            progress_callback("payload_validated")
        if adopt_checkpoint_tensors and not transactional:
            released = {"tensors": 0, "bytes": 0}
            runtime_snapshot = payload.get("core_runtime_state")
            if isinstance(runtime_snapshot, dict):
                _release_matching_checkpoint_tensor_owners(self, runtime_snapshot, _stats=released)
            else:
                moe_snapshot = payload.get("moe_cortex_state")
                if isinstance(moe_snapshot, dict):
                    _release_matching_checkpoint_tensor_owners(
                        self.moe_cortex, moe_snapshot, _stats=released)
            gc.collect()
            if callable(progress_callback):
                progress_callback("constructor_tensor_owners_released",
                                  released_tensors=released["tensors"],
                                  released_bytes=released["bytes"])
        try:
            def restore_payload():
                if callable(progress_callback):
                    progress_callback("restore_start")
                restored = self._load_self_contained_checkpoint_impl(
                    ckpt_path, strict_schema=strict_schema, preloaded_payload=payload,
                    mmap_backed=mmap_backed, progress_callback=progress_callback,
                    trusted_sha256=trusted_sha256, validation_info=validation_info,
                    checkpoint_mmap=mmap_used)
                if callable(progress_callback):
                    progress_callback("restore_complete")
                return restored
            if transactional:
                with _checkpoint_restore_transaction(self):
                    result = restore_payload()
            else:
                result = restore_payload()
            result["checkpoint_mmap_used"] = bool(mmap_used or preloaded_payload is not None and mmap)
            return result
        finally:
            del payload
            if raw_payload is not preloaded_payload:
                del raw_payload
            gc.collect()

    def _load_self_contained_checkpoint_impl(
        self,
        ckpt_path: Path,
        strict_schema: bool = True,
        preloaded_payload: Optional[Dict[str, object]] = None,
        mmap_backed: bool = False,
        progress_callback=None,
        trusted_sha256: Optional[str] = None,
        validation_info: Optional[Dict[str, object]] = None,
        checkpoint_mmap: bool = False,
    ) -> Dict[str, object]:
        """Загружает и валидирует самодостаточный чекпоинт (за один вызов `torch.load`!), восстанавливая проекторы
        `vsa_encoder_state`, `DendriticPlateauMatrixReadout`, `BA44AttractorSyntaxBridge`, `moe_cortex_state`,
        `son_motor_state`, `chemistry_state` и `ConversationalDialogueState` для 100% побайтового Round-Trip при ЛЮБОМ `seed`!"""
        ckpt_path = Path(ckpt_path)
        if preloaded_payload is None:
            if not ckpt_path.exists():
                raise CheckpointCompatibilityError(f"Checkpoint file not found: {ckpt_path}")
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        else:
            payload = preloaded_payload
        # The public loader has already validated the complete payload before
        # entering this implementation; reuse the receipt to avoid a second
        # full scan of mmap-backed storages.
        val_info = (validation_info if validation_info is not None else
                    validate_self_contained_checkpoint(
                        payload, expected_tokenizer_sha256=self.tokenizer_sha256,
                        strict_schema=strict_schema))
        if isinstance(payload.get("core_runtime_state"), dict):
            if callable(progress_callback):
                progress_callback("runtime_tree_restore_start")
            # Плоские дубликаты тензоров верхнего уровня (w_dend_out и прочие)
            # в v19-пути не используются — состояние берётся из
            # core_runtime_state. Ключи positional/branch/episode, используемые
            # checkpoint overlay, сохраняются.
            release_redundant_runtime_payload_fields(payload)
            shield_report = self.drop_legacy_shield_trace(payload)
            self.load_runtime_state(payload["core_runtime_state"], _transactional=False,
                                    mmap_backed=mmap_backed)
            if callable(progress_callback):
                progress_callback("runtime_tree_restore_complete")
            # Миграции после восстановления (новые поля, границы осей химии):
            # единая точка + видимый отчёт.
            self.apply_restore_migrations()
            if shield_report["dropped"]:
                # ПОСЛЕ восстановления: load_runtime_state удаляет атрибуты,
                # которых нет в снимке.
                self.legacy_shield_trace_dropped = shield_report
            readout = self.dendritic_plateau_readout
            # Наложение слоёв, которых нет в runtime-снимке (гиппокампальная
            # траектория эпизода, расширенное окно позиций): восстановление
            # снимка удаляет атрибуты, которых в нём не было.
            readout.apply_checkpoint_overlay(
                payload, adopt_checkpoint_tensors=mmap_backed)
            if not mmap_backed:
                readout.resize_output_capacity(len(readout.col_to_tok))
            self.loaded_checkpoint_path = str(ckpt_path)
            return val_info

        # 1. Восстанавливаем проекторы VSA-энкодера и перестраиваем кэш 64-мерных векторов (полная независимость от seed!)
        vsa_state = payload.get("vsa_encoder_state")
        if isinstance(vsa_state, dict):
            if callable(progress_callback):
                progress_callback("vsa_restore_start")
            if isinstance(vsa_state.get("micro_weights"), torch.Tensor):
                micro_weights = vsa_state["micro_weights"]
                self.vsa_encoder.hashed_sdr.micro_weights = (
                    micro_weights.to(dtype=torch.float32)
                    if mmap_backed else copy_checkpoint_tensor(micro_weights, dtype=torch.float32))
                if callable(progress_callback):
                    progress_callback("vsa_micro_weights_complete")
            if isinstance(vsa_state.get("base_active_bins"), torch.Tensor):
                base_active_bins = vsa_state["base_active_bins"]
                self.vsa_encoder.base_active_bins = (
                    base_active_bins.to(dtype=torch.uint8)
                    if mmap_backed else copy_checkpoint_tensor(base_active_bins, dtype=torch.uint8))
                if callable(progress_callback):
                    progress_callback("vsa_base_bins_complete")
            if isinstance(vsa_state.get("w_proj"), torch.Tensor):
                w_proj = vsa_state["w_proj"]
                self.vsa_encoder.w_proj = (
                    w_proj.to(dtype=torch.float32)
                    if mmap_backed else copy_checkpoint_tensor(w_proj, dtype=torch.float32))
                if callable(progress_callback):
                    progress_callback("vsa_projector_complete")
            self._vec64_cache.clear()
            for bid in range(2048):
                self._vec64_cache[bid] = self.vsa_encoder.project_token_to_cortex(bid)
                if callable(progress_callback) and (bid + 1) % 256 == 0:
                    progress_callback("vsa_cache_rebuilt_{}".format(bid + 1))
            for idx, trig_tid in self.ba44_syntax_bridge.connector_trigger_ids.items():
                self.ba44_syntax_bridge.connector_trigger_vecs[idx] = self.get_vec64(trig_tid)
        if callable(progress_callback):
            progress_callback("vsa_restore_complete")

        # 2. Восстанавливаем матрицу дендритных плато, проекторы pos_phase_vecs, w_basal_branch, w_apical_branch и CA3
        shield_report = self.drop_legacy_shield_trace(payload)
        if shield_report["dropped"]:
            self.legacy_shield_trace_dropped = shield_report
        if callable(progress_callback):
            progress_callback("readout_restore_start")
        self.dendritic_plateau_readout.load_state_dict(
            payload, adopt_checkpoint_tensors=mmap_backed)
        if callable(progress_callback):
            progress_callback("readout_restore_complete")

        # 3. Восстанавливаем состояние коры, мотора SON и нейрохимии
        moe_state = payload.get("moe_cortex_state")
        if isinstance(moe_state, dict):
            if "state" in moe_state:
                if callable(progress_callback):
                    progress_callback("moe_restore_start")
                self.moe_cortex.load_state_dict(
                    moe_state, adopt_checkpoint_tensors=mmap_backed,
                    copy_checkpoint_tensors=checkpoint_mmap)
                if callable(progress_callback):
                    progress_callback("moe_restore_complete")
            if isinstance(moe_state.get("homeostatic_expert_theta"), torch.Tensor):
                theta = moe_state["homeostatic_expert_theta"]
                self.moe_cortex.homeostatic_expert_theta = (
                    theta.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(theta, dtype=torch.float32))
            last_spikes = moe_state.get("last_col_spikes")
            if isinstance(last_spikes, dict):
                for k, v in last_spikes.items():
                    if isinstance(v, torch.Tensor):
                        self.moe_cortex._last_col_spikes[int(k)] = (
                            v.to(dtype=torch.float32) if mmap_backed
                            else copy_checkpoint_tensor(v, dtype=torch.float32))
            som_errs = moe_state.get("col_somatic_errors")
            api_errs = moe_state.get("col_apical_errors")
            if isinstance(som_errs, list) and isinstance(api_errs, list):
                for c_i, col in enumerate(self.moe_cortex.columns):
                    if c_i < len(som_errs):
                        col.dendrite.last_somatic_fep_error = float(som_errs[c_i])
                    if c_i < len(api_errs):
                        col.dendrite.last_apical_fep_error = float(api_errs[c_i])

        son_state = payload.get("son_motor_state")
        if isinstance(son_state, dict):
            if isinstance(son_state.get("w_basal_son"), torch.Tensor):
                value = son_state["w_basal_son"]
                self.son_column.w_basal_son = (
                    value.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(value, dtype=torch.float32))
            if isinstance(son_state.get("w_apical_son"), torch.Tensor):
                value = son_state["w_apical_son"]
                self.son_column.w_apical_son = (
                    value.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(value, dtype=torch.float32))
            if isinstance(son_state.get("w_rec_son"), torch.Tensor):
                value = son_state["w_rec_son"]
                self.son_column.w_rec_son = (
                    value.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(value, dtype=torch.float32))
            if isinstance(son_state.get("v_son"), torch.Tensor):
                value = son_state["v_son"]
                self.son_column.v_son = (
                    value.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(value, dtype=torch.float32))
        else:
            if isinstance(payload.get("son_w_basal"), torch.Tensor):
                value = payload["son_w_basal"]
                self.son_column.w_basal_son = (
                    value.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(value, dtype=torch.float32))
            if isinstance(payload.get("son_w_apical"), torch.Tensor):
                value = payload["son_w_apical"]
                self.son_column.w_apical_son = (
                    value.to(dtype=torch.float32) if mmap_backed
                    else copy_checkpoint_tensor(value, dtype=torch.float32))

        chem_state = payload.get("chemistry_state")
        if isinstance(chem_state, dict):
            # Состояние химии — в chemistry.s. Раньше сеттер шёл в сам chemistry,
            # где таких атрибутов нет ⇒ восстановление было молчаливым no-op.
            # Легаси-ключи старого формата переводим в актуальные.
            legacy = {"sht": "ht", "orexin": "ox", "adenosine": "ado", "cortisol": "cort"}
            chem_s = self.chemistry.s
            for k, v in chem_state.items():
                key = legacy.get(str(k), str(k))
                if hasattr(chem_s, key):
                    value = float(v)
                    # Аксиальные модуляторы ограничены физиологическим диапазоном
                    # (иначе, например, ach копился до 11.56 и все холинергические
                    # гейты насыщались). Приводим к диапазону при загрузке.
                    if key in ("da", "ne", "ach", "ht"):
                        value = max(0.0, min(2.0, value))
                    setattr(chem_s, key, value)
                elif hasattr(self.chemistry, key):
                    setattr(self.chemistry, key, float(v))
        # Опорное состояние модуляции: модель «у себя дома». Отклонения от него
        # (стресс, сон, новизна, награда) — это и есть разные состояния организма.
        self._neuromod_reference = self._raw_neuromod_gains()

        if isinstance(payload.get("w_ba44_bridge"), torch.Tensor):
            value = payload["w_ba44_bridge"]
            self.ba44_syntax_bridge.w_ba44_bridge = (
                value.to(dtype=torch.float32) if mmap_backed
                else copy_checkpoint_tensor(value, dtype=torch.float32))
        if isinstance(payload.get("w_stimulus_to_onset"), torch.Tensor):
            value = payload["w_stimulus_to_onset"]
            self.w_stimulus_to_onset = (
                value.to(dtype=torch.float32) if mmap_backed
                else copy_checkpoint_tensor(value, dtype=torch.float32))
        if isinstance(payload.get("w_readout"), torch.Tensor):
            pc = self._materialize_pc_readout()
            value = payload["w_readout"]
            converted = (value.to(device=pc.w_readout.device, dtype=torch.float32)
                         if mmap_backed else copy_checkpoint_tensor(value, dtype=torch.float32))
            pc.w_readout = converted
        if isinstance(payload.get("token_embed"), torch.Tensor):
            pc = self._materialize_pc_readout()
            value = payload["token_embed"]
            converted = (value.to(device=pc.token_embed.device, dtype=torch.float32)
                         if mmap_backed else copy_checkpoint_tensor(value, dtype=torch.float32))
            pc.token_embed = converted
        if isinstance(payload.get("conversational_state"), dict):
            self.dialogue_state.load_state_dict(payload["conversational_state"])
        self.total_pairs_trained = int(payload.get("total_pairs_trained", payload.get("total_elite_pairs_consolidated", 0)))
        self.total_tokens_trained = int(payload.get("total_tokens_trained", payload.get("total_consolidated_tokens", 0)))
        # Legacy checkpoints contain no provenance: do not invent a ledger from weights.
        self.language_memory_records = load_runtime_tree([], payload.get("language_memory_records", []))
        self._rebuild_language_memory_record_index()
        loop_state = payload.get("spiking_language_state")
        if isinstance(loop_state, dict):
            if callable(progress_callback):
                progress_callback("sll_restore_start")
            self.spiking_language_loop.load_state_dict(
                loop_state, copy_checkpoint_tensors=checkpoint_mmap)
            if callable(progress_callback):
                progress_callback("sll_restore_complete")
        runtime = payload.get("core_runtime_state")
        if isinstance(runtime, dict):
            # Копия обязательна: mmap-отображение на Windows доступно только
            # для чтения; explicit mmap-backed loads use private COW storages.
            self.load_runtime_state(runtime, _transactional=False,
                                    mmap_backed=mmap_backed,
                                    checkpoint_mmap=checkpoint_mmap)
            # Те же миграции, что и в v19-пути (новые поля, границы химии).
            self.apply_restore_migrations()
        self.loaded_checkpoint_path = str(ckpt_path)
        return val_info


