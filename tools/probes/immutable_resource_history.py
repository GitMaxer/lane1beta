"""Detached in-memory history of explicitly selected resource tensors.

No native owner, arbitrary tree, persistence, archive decoder or checkpoint
API. Immutable represented CPU tensor bytes deduplicate by exact typed content;
absolute provided physical ticks are never interpolated. The byte limit is a
specified logical retained-content budget, NOT Python/allocator/process RSS.
Single quiescent caller; no concurrent/external writer guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct
import sys
from typing import Dict, Tuple

import torch

_MAX_BYTES = 64 * 1024 * 1024
_MAX_FRAMES = 4096
_MAX_FIELDS = 32
_MAX_TICK = (1 << 63) - 1
_DTYPES = {torch.float32: (1, 4), torch.float64: (2, 8),
           torch.int32: (3, 4), torch.int64: (4, 8),
           torch.bool: (5, 1), torch.uint8: (6, 1)}
_PIN = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}\Z")
_MAGIC = b"lane1.detached.resource.history.value.v1\0"


def _int(value, minimum, maximum, what):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid {what}")
    return value


def _pin(value, what):
    if type(value) is not str or _PIN.fullmatch(value) is None:
        raise ValueError(f"invalid {what}")
    return value


@dataclass(frozen=True)
class TensorField:
    """Fixed flat channel geometry; a scalar uses shape=()."""
    name: str
    dtype: torch.dtype
    shape: Tuple[int, ...]

    def __post_init__(self):
        if type(self.name) is not str or _NAME.fullmatch(self.name) is None:
            raise ValueError("invalid resource field name")
        if type(self.dtype) is not torch.dtype or self.dtype not in _DTYPES:
            raise ValueError("unsupported resource field dtype")
        if (type(self.shape) is not tuple or len(self.shape) > 8
                or any(type(n) is not int or n <= 0 or n > _MAX_BYTES for n in self.shape)):
            raise ValueError("invalid resource field shape")
        if self.nbytes > _MAX_BYTES:
            raise ValueError("resource field byte limit")

    @property
    def nbytes(self):
        return math.prod(self.shape) * _DTYPES[self.dtype][1]


@dataclass(frozen=True)
class HistoryManifest:
    source_pin: str
    tick_period_ns: int
    fields: Tuple[TensorField, ...]
    byteorder: str
    geometry_sha256: str


@dataclass(frozen=True)
class FrameReceipt:
    """Immutable observation reference, not a reconstruction of an owner."""
    tick: int
    geometry_sha256: str
    value_digests: Tuple[Tuple[str, str], ...]


@dataclass(frozen=True)
class HistoryBudget:
    frames: int
    unique_payloads: int
    references: int
    payload_bytes: int
    header_bytes: int
    frame_index_bytes: int
    blob_index_bytes: int
    retained_logical_bytes: int


@dataclass(frozen=True)
class _Blob:
    dtype: torch.dtype
    shape: Tuple[int, ...]
    raw: bytes

    @property
    def index_bytes(self):
        # Defined logical record: digest32 + payload length8 + dtype1 +
        # rank1 + dimensions8 each + reference count8. Not Python overhead.
        return 50 + 8 * len(self.shape)


@dataclass(frozen=True)
class _State:
    frames: Dict[int, FrameReceipt]
    blobs: Dict[str, _Blob]
    refcounts: Dict[str, int]
    last_tick: int | None
    payload_bytes: int
    blob_index_bytes: int
    references: int


def _value_digest(blob):
    code, _size = _DTYPES[blob.dtype]
    meta = struct.pack("<BBQ", code, len(blob.shape), len(blob.raw)) + b"".join(
        struct.pack("<Q", n) for n in blob.shape)
    h = hashlib.sha256(_MAGIC); h.update(meta); h.update(blob.raw)
    return h.hexdigest()


class ImmutableResourceHistory:
    """Bounded exact-value observer, not a live resource owner.

    Logical retained budget = immutable raw unique payload bytes + fixed
    canonical geometry header bytes + 8-byte tick/32-byte per-field reference
    for every retained frame + defined per-blob metadata/reference count.
    Separate max_capture_bytes bounds aggregate raw input per append before
    any copy, independent of dedup. Python object/allocator/transient/Torch
    overhead and caller storage are deliberately NOT included in this metric.
    Invalid/over-budget append rejects atomically; explicit discard only.
    """
    def __init__(self, *, source_pin: str, tick_period_ns: int,
                 fields: Tuple[TensorField, ...], max_retained_bytes: int,
                 max_frames: int = 1024, max_capture_bytes: int | None = None):
        source_pin = _pin(source_pin, "source pin")
        tick_period_ns = _int(tick_period_ns, 1, _MAX_TICK, "tick period")
        max_retained_bytes = _int(max_retained_bytes, 1, _MAX_BYTES, "retained budget")
        max_frames = _int(max_frames, 1, _MAX_FRAMES, "frame budget")
        if max_capture_bytes is None:
            max_capture_bytes = max_retained_bytes
        max_capture_bytes = _int(max_capture_bytes, 1, _MAX_BYTES, "capture budget")
        if (type(fields) is not tuple or not 1 <= len(fields) <= _MAX_FIELDS
                or any(type(f) is not TensorField for f in fields)
                or len({f.name for f in fields}) != len(fields)):
            raise ValueError("invalid fixed resource field inventory")
        fields = tuple(sorted(fields, key=lambda f: f.name))
        if sum(f.nbytes for f in fields) > max_capture_bytes:
            raise ValueError("fixed resource geometry exceeds capture budget")
        # Canonical generated flat geometry only; no external parser/input.
        header = json.dumps({"schema": "lane1.detached.resource.history.v1",
            "source_pin": source_pin, "tick_period_ns": tick_period_ns,
            "byteorder": sys.byteorder,
            "fields": [{"name": f.name, "dtype": str(f.dtype), "shape": list(f.shape)} for f in fields]},
            sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        if len(header) > max_retained_bytes:
            raise ValueError("geometry header exceeds retained budget")
        self._manifest = HistoryManifest(source_pin, tick_period_ns, fields,
                                         sys.byteorder, hashlib.sha256(header).hexdigest())
        self._header_bytes = len(header)
        self._max_retained_bytes = max_retained_bytes
        self._max_capture_bytes = max_capture_bytes
        self._max_frames = max_frames
        self._fields_by_name = {f.name: f for f in fields}
        self._state = _State({}, {}, {}, None, 0, 0, 0)

    @property
    def manifest(self):
        return self._manifest

    @property
    def last_observed_tick(self):
        return self._state.last_tick

    def _budget(self, state):
        # Counters are staged in the same immutable state as the actual
        # frame inventory. Only newly admitted/dead typed values contribute.
        payload = state.payload_bytes
        refs = state.references
        frame_index = 8 * len(state.frames) + 32 * refs
        blob_index = state.blob_index_bytes
        return HistoryBudget(len(state.frames), len(state.blobs), refs,
                             payload, self._header_bytes, frame_index, blob_index,
                             payload + self._header_bytes + frame_index + blob_index)

    def budget(self):
        return self._budget(self._state)

    def observed_ticks(self):
        return tuple(self._state.frames)

    def _preflight(self, values):
        if (type(values) is not dict or set(values) != set(self._fields_by_name)
                or any(type(k) is not str for k in values)):
            raise ValueError("resource value inventory differs from manifest")
        spans = []; versions = []
        for f in self._manifest.fields:
            t = values[f.name]
            if (type(t) is not torch.Tensor or t.device.type != "cpu" or t.layout != torch.strided
                    or t.dtype != f.dtype or tuple(t.shape) != f.shape
                    or t.requires_grad or t.is_conj() or t.is_neg()
                    or not t.is_contiguous() or t.storage_offset() != 0 or t._base is not None):
                raise ValueError(f"unsupported or non-owning resource tensor: {f.name}")
            storage = t.untyped_storage()
            ptr = storage.data_ptr(); nbytes = storage.nbytes()
            if ptr <= 0 or nbytes != f.nbytes:
                raise ValueError(f"unsupported resource storage geometry: {f.name}")
            for lo, hi in spans:
                if ptr < hi and lo < ptr + nbytes:
                    raise ValueError("resource input tensors share/overlap storage")
            spans.append((ptr, ptr + nbytes))
            try:
                version = t._version
            except RuntimeError as exc:
                raise ValueError("resource tensor must support version observation") from exc
            versions.append((t, version, ptr, nbytes))
        if sum(n for _a, _v, _p, n in versions) > self._max_capture_bytes:
            raise ValueError("resource capture byte budget exceeded")
        return versions

    @torch.no_grad()
    def append(self, *, tick: int, source_pin: str, geometry_sha256: str,
               values: Dict[str, torch.Tensor]):
        tick = _int(tick, 0, _MAX_TICK, "physical tick")
        if (type(source_pin) is not str or type(geometry_sha256) is not str
                or source_pin != self._manifest.source_pin or geometry_sha256 != self._manifest.geometry_sha256):
            raise ValueError("resource source/geometry pin mismatch")
        old = self._state
        if old.last_tick is not None and tick <= old.last_tick:
            raise ValueError("resource physical ticks must increase strictly")
        if len(old.frames) >= self._max_frames:
            raise ValueError("resource frame budget exceeded; explicit discard required")
        versions = self._preflight(values)
        # Fixed schema maximum has already been checked before any byte copy.
        pending = {}; refs = []
        for f, (t, _v, _ptr, _n) in zip(self._manifest.fields, versions):
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                raise ValueError(f"nonfinite observed resource: {f.name}")
            raw = t.detach().numpy().tobytes(order="C")
            if len(raw) != f.nbytes:
                raise ValueError("observed resource byte length differs from geometry")
            if f.dtype == torch.bool and any(b not in (0, 1) for b in raw):
                raise ValueError("noncanonical observed boolean resource")
            blob = _Blob(f.dtype, f.shape, raw); key = _value_digest(blob)
            existing = pending.get(key, old.blobs.get(key))
            if existing is not None:
                # Exact typed bytes, not hash equality alone, qualify reuse.
                if existing != blob:
                    raise ValueError("nonidentical resource values share a content identity")
            else:
                pending[key] = blob
            refs.append((f.name, key))
        for t, version, ptr, nbytes in versions:
            st = t.untyped_storage()
            if t._version != version or st.data_ptr() != ptr or st.nbytes() != nbytes:
                raise RuntimeError("observed resource changed during capture")
        receipt = FrameReceipt(tick, self._manifest.geometry_sha256, tuple(refs))
        frames = {**old.frames, tick: receipt}
        blobs = {**old.blobs, **pending}
        counts = dict(old.refcounts)
        for _, key in refs:
            counts[key] = counts.get(key, 0) + 1
        candidate = _State(frames, blobs, counts, tick,
                           old.payload_bytes + sum(len(b.raw) for b in pending.values()),
                           old.blob_index_bytes + sum(b.index_bytes for b in pending.values()),
                           old.references + len(refs))
        if self._budget(candidate).retained_logical_bytes > self._max_retained_bytes:
            raise ValueError("resource retained logical byte budget exceeded; explicit discard required")
        # Commit only after every input/identity/budget check. Stored raw bytes
        # are immutable copies; no caller tensor/owner reference is retained.
        self._state = candidate
        return receipt

    def frame(self, tick: int):
        tick = _int(tick, 0, _MAX_TICK, "physical tick")
        return self._state.frames[tick]

    @torch.no_grad()
    def value(self, tick: int, name: str):
        """Fresh independent exact CPU value at the observed tick; no owner load."""
        if type(name) is not str or name not in self._fields_by_name:
            raise KeyError("unknown resource field")
        receipt = self.frame(tick)
        key = dict(receipt.value_digests)[name]
        blob = self._state.blobs[key]
        out = torch.empty(blob.shape, dtype=blob.dtype, device="cpu")
        # Own storage; never expose or alias retained immutable bytes.
        source = torch.frombuffer(bytearray(blob.raw), dtype=torch.uint8)
        out.reshape(-1).view(torch.uint8).copy_(source)
        return out

    def discard_before(self, tick: int):
        """Explicitly release observations < tick; chronology never rewinds."""
        tick = _int(tick, 0, _MAX_TICK, "physical tick")
        old = self._state; frames = {}; counts = dict(old.refcounts)
        payload_bytes = old.payload_bytes; blob_index_bytes = old.blob_index_bytes
        references = old.references
        for stamp, f in old.frames.items():
            if stamp >= tick:
                frames[stamp] = f
                continue
            for _, key in f.value_digests:
                counts[key] -= 1
                references -= 1
                if counts[key] == 0:
                    del counts[key]
                    b = old.blobs[key]
                    payload_bytes -= len(b.raw)
                    blob_index_bytes -= b.index_bytes
        blobs = {k: b for k, b in old.blobs.items() if k in counts}
        self._state = _State(frames, blobs, counts, old.last_tick,
                             payload_bytes, blob_index_bytes, references)
        return len(old.frames) - len(frames)
