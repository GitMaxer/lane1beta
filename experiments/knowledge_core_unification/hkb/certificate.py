"""Directional read certificates for the HKB-01 mixed precision chart.

The reference is the *decoded* joint512 FP32 chart for the same observations.
Only the guard and six upward-rounded bounds per active facet survive packing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .contract import LABELS, require

TOLERANCE = 1e-5
# Both paths normalize three non-negative float64 components, perform a
# three-term mixture and normalize again. Also cover the wire sum tolerance.
ROUNDING = 4e-12


def _bound(x):
    """0 means exact, 255 unavailable. Codes 1..254 bound by 2**(code-254)."""
    if x == 0:
        return 0
    _, exponent = math.frexp(x)
    return max(1, min(254, 254 + exponent))


def _errors(reference, compact):
    groups, seen, j = reference
    n, bits, alt = compact
    require((groups, seen) == (n, bits), "support mismatch")
    for direction, (left, right) in enumerate(((j, alt), (j.T, alt.T))):
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            if not (seen & (1 << (3 * direction + i))) or min(a.sum(), b.sum()) < 1e-6:
                yield 255
            else:
                yield _bound(np.max(np.abs(a / a.sum() - b / b.sum())))


@dataclass(frozen=True)
class Decision:
    label: str
    distribution: tuple
    support: int
    candidates: tuple
    error_bound: float


@dataclass(frozen=True)
class CertifiedChart:
    compact: object
    bounds: bytes
    codec = "certified"

    @property
    def width(self):
        return self.compact.width

    @property
    def payload(self):
        return self.compact.payload + self.bounds

    @classmethod
    def build(cls, reference, compact):
        require(reference.codec == "joint512" and compact.codec == "guarded"
                and reference.mask == compact.mask, "incompatible charts")
        bounds = bytearray()
        for i in range(64):
            if compact.mask & (1 << i):
                bounds.extend(_errors(reference.row(i), compact.row(i)))
        return cls(compact, bytes(bounds))

    def decisions(self, micro, *, reverse=False):
        result = []
        for i, w in micro:
            weights = np.asarray(w, dtype=float)
            require(weights.shape == (3,) and np.all(weights >= 0)
                    and abs(weights.sum() - 1) <= 1e-12, "invalid simplex")
            features = self.compact.predict(((i, w),), reverse=reverse)
            if not features:
                continue
            offset = 6 * (self.compact.mask & ((1 << i) - 1)).bit_count()
            offset += 3 * int(reverse)
            codes = self.bounds[offset:offset+3]
            if any(p and c == 255 for p, c in zip(w, codes, strict=True)):
                continue
            error = ROUNDING + math.fsum(
                p * 2.0 ** (c - 254) for p, c in zip(w, codes, strict=True) if c
            )
            _, scores, groups = features[0]
            cut = TOLERANCE + 2 * error
            candidates = tuple(k for k, s in enumerate(scores) if max(scores) - s <= cut)
            result.append(Decision(LABELS[i], scores, groups, candidates, error))
        return tuple(result)

    def predict(self, micro, *, reverse=False):
        """Suppress ambiguous outputs even for legacy consumers using argmax."""
        return tuple((d.label, d.distribution, d.support)
                     for d in self.decisions(micro, reverse=reverse)
                     if len(d.candidates) == 1)
