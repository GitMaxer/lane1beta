"""HMCE layout for a detached reader. A packed input is never a witness."""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .contract import LABELS, Query, require

# 43*44/2 = 946 lattice points in ten bits. Includes the centroid AND midpoints.
DEN = 42
_START = tuple(a * (2 * DEN + 3 - a) // 2 for a in range(DEN + 2))


def _rank(weights):
    # Nearest constrained integer allocation. Keep all observed endpoints.
    raw = np.asarray(weights) * DEN
    counts = np.maximum(np.floor(raw).astype(int), raw > 0)
    while counts.sum() > DEN:
        counts[np.argmax(np.where(counts > 1, counts - raw, -np.inf))] -= 1
    while counts.sum() < DEN:
        counts[np.argmax(raw - counts)] += 1
    return _START[counts[0]] + int(counts[1])


def _unrank(code):
    from bisect import bisect_right

    require(0 <= code < _START[-1], "reserved triangle code")
    a = bisect_right(_START, code) - 1
    b = code - _START[a]
    return a / DEN, b / DEN, (DEN - a - b) / DEN


@dataclass(frozen=True)
class Field:
    """Ascending (facet, integer level, simplex) rows. Masks use HMCE bit order."""
    rows: tuple

    def __post_init__(self):
        last = -1
        for i, level, w in self.rows:
            require(type(i) is int and last < i < 64 and type(level) is int
                    and 0 <= level < 64 and len(w) == 3 and all(0 <= p <= 1 for p in w)
                    and abs(sum(w) - 1) <= 1e-12, "invalid field")
            last = i

    @classmethod
    def from_query(cls, query: Query):
        require(query.levels is not None, "explicit v2 levels required")
        levels = dict(query.levels)
        return cls(tuple((i, levels[i], w) for i, w in query.micro))

    @property
    def mask(self):
        return sum(1 << i for i, _, _ in self.rows)

    def vector(self):
        out = np.zeros((64, 4), dtype="<f4")
        for i, level, w in self.rows:
            out[i] = level / 63, *w
        return out.ravel()

    def pack(self):
        return self.mask.to_bytes(8, "little") + b"".join(
            struct.pack("<H", (level << 10) | _rank(w)) for _, level, w in self.rows
        )

    @classmethod
    def unpack(cls, payload):
        require(type(payload) is bytes and len(payload) >= 8, "invalid packed field")
        mask = int.from_bytes(payload[:8], "little")
        require(len(payload) == 8 + 2 * mask.bit_count(), "bad field length")
        words = struct.iter_unpack("<H", payload[8:])
        facets = (i for i in range(len(LABELS)) if mask & (1 << i))
        return cls(tuple((i, x >> 10, _unrank(x & 1023))
                         for i, (x,) in zip(facets, words, strict=True)))
