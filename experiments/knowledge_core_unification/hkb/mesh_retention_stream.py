"""Incremental, single-writer updates with the exact HKB-13 admission rules.

The archive is still needed for a cold rebuild. A live update needs only
changed support pairs and the original independent verification panel.
"""

from __future__ import annotations

from copy import copy
from hashlib import sha256

import numpy as np

from .contract import require
from .mesh_accumulation import MAX_PAIRS, AccumulatingMemory, _prefix_id
from .mesh_attention import _frozen, _pin
from .mesh_retention import RANK, RetainedReader, _Prior
from .mesh_selectivity import _tuning_panel

VERSION = "hkb.mesh.retention.stream.v1"


def _identity(source, group, prefix):
    return (_pin(["source", source]), _pin(["group", group]), prefix)


class RetentionStream:
    """A pinned tuning set, an independently evolving M and a revocable reader.

    The stream generation authorizes writes. The reader has the same generation
    as a full RetainedReader rebuild and owns all read and budget checks.
    """

    def __init__(self, reader, tuning):
        memory = AccumulatingMemory(reader)
        require(reader._profile is not None, "verified reader required")
        keys, base, residual, _, self._tuning = _tuning_panel(memory, tuning)
        self._prior = _Prior.fit(keys, base, residual)
        # Exclude renamed tuning inputs from all future writes, without storing
        # the tuning frames, raw labels or a response table.
        self._reserved = frozenset(
            token
            for w in tuning[::2]
            for token in _identity(w.source, w.group, _prefix_id(w.array()[:2]))
        )
        self._memory = memory
        self._active = None
        self._generation = self._seal(memory, None)
        require(self.current(), "concurrent initialization")

    @property
    def generation(self):
        return self._generation

    @property
    def reader(self):
        """None before the first write or after revoking the last pair."""
        require(self.current(), "stale stream")
        return self._active

    def receipts(self):
        require(self.current(), "stale stream")
        return self._memory.receipts()

    def _seal(self, memory, active):
        return self._digest(memory.generation, active.generation if active else None)

    def _digest(self, memory_version, reader_version):
        return _pin(
            [
                VERSION,
                self._tuning,
                self._prior.seal(),
                sorted(self._reserved),
                memory_version,
                reader_version,
            ]
        )

    def current(self):
        try:
            active = self._active
            return (
                self._seal(self._memory, active) == self.generation
                and self._memory.current()
                and (active is None or active.current())
            )
        except (AttributeError, TypeError, ValueError):
            return False

    def _compile(self, candidate, opened, verified):
        if not candidate._state.sources:
            return None
        previous = {}
        if self._active is not None:
            previous = dict(
                zip(self._memory._state.sources, self._active._codes, strict=True)
            )
        codes = []
        for source in candidate._state.sources:
            if source in previous:
                codes.append(previous[source])
                continue
            require(
                self._reserved.isdisjoint(
                    _identity(source.source, source.group, source.prefix)
                ),
                "tuning overlap",
            )
            keys, base = opened[source.source]
            codes.append(self._prior.code(keys, base)[0])
        return self._bind(candidate, _frozen(np.stack(codes)), verified)

    def _bind(self, candidate, codes, verified):
        model = RetainedReader.__new__(RetainedReader)
        model._bind(
            candidate,
            self._prior,
            codes,
            self._tuning,
            verified,
            candidate.generation,
        )
        return model

    def checkpoint(self):
        """One count byte, optional reader receipt and local codes, then HKB-10 M."""
        require(self.current(), "stale stream")
        n = len(self._memory._state.sources)
        header = bytes([n])
        if n:
            header += (
                bytes.fromhex(self._active.generation) + self._active._codes.tobytes()
            )
        return header + self._memory.checkpoint()

    @classmethod
    def restore(cls, reader, tuning, verification, packet, *, expected):
        """Restore under a separately trusted generation, without support frames.

        Authenticate the inner M receipt against the stream pin before opening
        it. The rebuilt reader seal covers the full code block and gate values.
        """
        require(
            type(expected) is str
            and type(packet) is bytes
            and 0 < len(packet) <= (2 << 20) + 33 + MAX_PAIRS * RANK * 8
            and packet[0] <= MAX_PAIRS,
            "invalid stream checkpoint",
        )
        n = packet[0]
        offset = 33 + n * RANK * 8 if n else 1
        require(offset < len(packet), "truncated stream checkpoint")
        raw = packet[offset:]
        version = sha256(raw).hexdigest()
        receipt = packet[1:33].hex() if n else None
        stream = cls(reader, tuning)
        require(
            stream._digest(version, receipt) == expected, "stream checkpoint mismatch"
        )
        memory = AccumulatingMemory.restore(reader, raw, expected=version)
        require(len(memory._state.sources) == n, "stream checkpoint count")
        verified = RetainedReader._verified_panel(memory, verification)
        if n:
            codes = np.frombuffer(packet[33:offset], dtype="<f8").reshape(n, RANK)
            require(np.isfinite(codes).all(), "invalid stored codes")
            stream._active = stream._bind(memory, codes, verified)
        stream._memory, stream._generation = memory, expected
        require(stream.current(), "stream checkpoint drift")
        return stream

    def revise(self, rows=(), *, verification, expected, revoke=()):
        """Validate a whole candidate before expiring any current read session."""
        require(self.current() and expected == self.generation, "stale stream")
        memory = self._memory
        verified = RetainedReader._verified_panel(memory, verification)
        state, opened = memory._prepare(
            rows, expected=memory.generation, revoke=revoke, collect=True
        )
        if state is memory._state:
            return self.generation

        # Share the fixed reader and immutable arrays, never the publication slot.
        candidate = copy(memory)
        candidate._state = state
        candidate._generation = state.seal(memory._scope)
        active = self._compile(candidate, opened, verified)
        generation = self._seal(candidate, active)
        require(
            self.current() and expected == self.generation and candidate.current(),
            "concurrent revision",
        )
        # All potentially failing work is complete. Updating the same memory
        # object invalidates old sessions, including on complete withdrawal.
        if active is not None:
            active._memory = memory
        memory._state, memory._generation = state, candidate.generation
        self._active, self._generation = active, generation
        return generation
