"""Private, exact paused-recipient checkpoint for TRACE-FIRST.

The caller exclusively pauses the *actual* recipient. An anchor is a private
runtime before-image, not a transferable knowledge package. Do not upload it
or reconstruct an organism from its seed. A trusted receipt must travel
separately from the private checkpoint. No function installs candidate weights.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import tempfile

import torch

from ziwago.organism.trainer_handoff import HandoffError, _quiescent, _tick, data_sha256
from ziwago.organism.native_slot_bundle import _anchor, _inventory

FORMAT = "ziwago.trace-private-anchor.v1"
_STATIC_ANCHOR_KEYS = (
    "runtime_version", "seed", "runtime_source_sha256", "torch_version",
    "tokenizer_sha256", "topology", "role_vsa_sha", "binding_slice",
)


def _device_tree(state):
    """The native digest is device-independent; additionally pin every tensor device."""
    if isinstance(state, torch.Tensor):
        return ("tensor-device", str(state.device))
    if isinstance(state, dict):
        return {k: _device_tree(v) for k, v in state.items()}
    if isinstance(state, list):
        return [_device_tree(v) for v in state]
    if isinstance(state, tuple):
        return tuple(_device_tree(v) for v in state)
    return None


def _current(core):
    _quiescent(core)
    _, paths, owners, constraints, kinds = _inventory(core)
    anchor = _anchor(core, paths, owners)
    owner_devices = {k: str(v.device) for k, v in owners.items()}
    # A same-shape restored object cannot silently reinterpret an address.
    return anchor, paths, data_sha256(owner_devices), data_sha256(constraints), data_sha256(kinds)


def _capture(core, anchor, paths):
    versions = {}
    state = core.export_runtime_state(reuse_tensors=True, versions=versions)
    if state.get("runtime_version") != anchor["runtime_version"]:
        raise HandoffError("Runtime snapshot version changed")
    if (data_sha256(state) != anchor["runtime_sha256"] or
            data_sha256(state, omit_paths=paths.values()) != anchor["non_weight_state_sha256"] or
            _tick(core) != anchor["physical_tick"] or
            any(t._version != v for t, v in versions.values())):
        raise HandoffError("Recipient changed while capturing exact paused anchor")
    return state, versions


def _file_info(path):
    """Reject symlinks/nonregular files; ensure private mode on POSIX."""
    s = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(s.st_mode):
        raise HandoffError("Anchor must be a regular, non-symlink private file")
    if os.name == "posix" and (s.st_mode & (stat.S_IRWXG | stat.S_IRWXO) or
                              s.st_uid != os.getuid()):
        raise HandoffError("Anchor is not an owner-only private file")
    # Windows chmod cannot enforce ACLs; caller chooses private directory.
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _file_sha256(path):
    identity = _file_info(path)
    with path.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    if _file_info(path) != identity:
        raise HandoffError("Checkpoint changed during hash")
    return h, identity[2]


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _validate_receipt(receipt):
    required = {"format", "anchor", "file_sha256", "file_bytes", "device_layout_sha256",
                "owner_devices_sha256", "constraints_sha256", "slot_types_sha256"}
    if (not isinstance(receipt, dict) or set(receipt) != required or receipt["format"] != FORMAT or
            not isinstance(receipt["anchor"], dict) or
            type(receipt["file_bytes"]) is not int or receipt["file_bytes"] <= 0 or
            any(not _sha(receipt[k]) for k in required if k.endswith("_sha256"))):
        raise HandoffError("A trusted exact-anchor receipt is required")
    anchor_keys = set(_STATIC_ANCHOR_KEYS) | {"physical_tick", "runtime_sha256", "non_weight_state_sha256"}
    if (set(receipt["anchor"]) != anchor_keys or
            any(not _sha(receipt["anchor"][k]) for k in ("runtime_sha256", "non_weight_state_sha256",
                                                       "runtime_source_sha256", "tokenizer_sha256", "role_vsa_sha"))):
        raise HandoffError("Invalid native anchor metadata")


def _static_match(current, receipt):
    anchor, _, owner_devices, constraints, kinds = current
    if (any(anchor[k] != receipt["anchor"][k] for k in _STATIC_ANCHOR_KEYS) or
            owner_devices != receipt["owner_devices_sha256"] or
            constraints != receipt["constraints_sha256"] or kinds != receipt["slot_types_sha256"]):
        raise HandoffError("Recipient source, vocabulary, role, geometry or device mismatch")


def _assert_current(core, receipt):
    current = _current(core)
    _static_match(current, receipt)
    if current[0] != receipt["anchor"]:
        raise HandoffError("Recipient is not the exact paused anchor (state/RNG/clock mismatch)")
    state, _versions = _capture(core, current[0], current[1])
    if data_sha256(_device_tree(state)) != receipt["device_layout_sha256"]:
        raise HandoffError("Recipient full tensor device layout differs from anchor")
    return current


def _read_anchor(path, receipt, current):
    _validate_receipt(receipt)
    _static_match(current, receipt)
    identity = _file_info(path)
    if _file_sha256(path) != (receipt["file_sha256"], receipt["file_bytes"]):
        raise HandoffError("Private anchor artifact digest/size mismatch")
    # No map_location override: device layout is part of the preflight.
    # Linux mmap reduces CPU RAM; Windows native restore kernels have historical
    # read-only mmap issues, so use ordinary load there. GPU memory unbenchmarked.
    use_mmap = os.name != "nt"
    obj = torch.load(str(path), weights_only=True, mmap=use_mmap)
    if _file_info(path) != identity or _file_sha256(path) != (receipt["file_sha256"], receipt["file_bytes"]):
        raise HandoffError("Private anchor artifact changed during load")
    if (not isinstance(obj, dict) or set(obj) != {"format", "anchor", "state"} or
            obj["format"] != FORMAT or obj["anchor"] != receipt["anchor"]):
        raise HandoffError("Anchor artifact metadata differs from trusted receipt")
    state = obj["state"]
    if (not isinstance(state, dict) or state.get("runtime_version") != receipt["anchor"]["runtime_version"] or
            data_sha256(state) != receipt["anchor"]["runtime_sha256"] or
            data_sha256(state, omit_paths=current[1].values()) != receipt["anchor"]["non_weight_state_sha256"] or
            data_sha256(_device_tree(state)) != receipt["device_layout_sha256"]):
        raise HandoffError("Checkpoint runtime/device bytes differ from trusted receipt")
    return state


def save_trace_anchor(core, path):
    """Capture and readback-verify immutable full-runtime bytes; no clobber.

    Creates a 0600 file atomically, on a private caller-chosen filesystem
    supporting hard links. Save immediately before detached fitting. The
    returned receipt is the trust root for subsequent preflight; persist it
    privately and separately. This does not yet test the runtime restore.
    """
    path = Path(path)
    if not path.parent.is_dir():
        raise HandoffError("Caller must supply an existing private anchor directory")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    current = _current(core)
    anchor, paths, owners, constraints, kinds = current
    state, versions = _capture(core, anchor, paths)
    layout = data_sha256(_device_tree(state))
    fd, temp = tempfile.mkstemp(prefix=".trace-anchor-", dir=path.parent)
    temp = Path(temp)
    try:
        # mkstemp uses 0600. Passing the handle avoids an intermediate
        # publicly readable file. Preserve device tags and exact runtime tree.
        with os.fdopen(fd, "wb") as stream:
            torch.save({"format": FORMAT, "anchor": anchor, "state": state}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if _tick(core) != anchor["physical_tick"] or any(t._version != v for t, v in versions.values()):
            raise HandoffError("Recipient advanced during checkpoint write")
        sha, size = _file_sha256(temp)
        receipt = {"format": FORMAT, "anchor": anchor, "file_sha256": sha, "file_bytes": size,
                   "device_layout_sha256": layout, "owner_devices_sha256": owners,
                   "constraints_sha256": constraints, "slot_types_sha256": kinds}
        del state
        readback = _read_anchor(temp, receipt, current)
        del readback
        _assert_current(core, receipt)
        # A link publishes atomically without replacing an existing owner's
        # checkpoint; rename/replace would introduce a dangerous race.
        os.link(temp, path)
        _sync_directory(path.parent)
        return receipt
    finally:
        temp.unlink(missing_ok=True)


class _PreflightRollback(Exception):
    pass


def preflight_trace_anchor(core, path, receipt):
    """Prove a real restore round-trip on the *already exact paused* recipient.

    Reject stale originals before touching them. Restore in the native
    transactional before-image guard and explicitly roll back even on success
    to preserve external epoch/observer state. No training or physical tick.
    This may involve a second disk before-image; use once before expensive fit.
    """
    _validate_receipt(receipt)
    current = _assert_current(core, receipt)
    state = _read_anchor(Path(path), receipt, current)
    from ziwago.organism.flat import _checkpoint_restore_transaction
    try:
        with _checkpoint_restore_transaction(core):
            core.load_runtime_state(state, remove_missing_attributes=True, _transactional=False)
            _assert_current(core, receipt)
            raise _PreflightRollback()
    except _PreflightRollback:
        pass
    finally:
        _assert_current(core, receipt)
    return {"status": "EXACT_ANCHOR_VERIFIED", "anchor": receipt["anchor"],
            "file_sha256": receipt["file_sha256"], "restore_verified": True,
            "original_restored": True, "actual_native_ticks": 0}


def save_and_preflight_trace_anchor(core, path):
    """Convenience for callers; deliberately returns receipt, not a live verdict."""
    receipt = save_trace_anchor(core, path)
    preflight_trace_anchor(core, path, receipt)
    return receipt


def restore_trace_anchor(core, path, receipt, *, disposable=False):
    """Restore a private before-image on an explicitly disposable recipient.

    The caller owns an actual disposable compatible recipient. This function
    does not instantiate a replacement from the seed. Static source/device
    checks and post-restore exact digests are mandatory. Never use to rewind a
    living original. Checkpoint restore is not knowledge acceptance.
    """
    if disposable is not True:
        raise HandoffError("Explicit disposable recipient required for anchor restore")
    _validate_receipt(receipt)
    current = _current(core)
    state = _read_anchor(Path(path), receipt, current)
    from ziwago.organism.flat import _checkpoint_restore_transaction
    with _checkpoint_restore_transaction(core):
        core.load_runtime_state(state, remove_missing_attributes=True, _transactional=False)
        _assert_current(core, receipt)
    return {"status": "EXACT_ANCHOR_RESTORED_DISPOSABLE", "anchor": receipt["anchor"],
            "file_sha256": receipt["file_sha256"], "restore_verified": True,
            "assimilation_claimed": False, "actual_native_ticks": 0}
