"""Readout-neutral temporary geometric constraints, never HKB assertions.

The caller supplies candidate coordinates and current source versions. A result
is a geometric candidate, not an observed fact or permission to write HKB.
Inspired by GeometrE's explicit projection/intersection/exclusion semantics,
with oriented linear regions and conservative numerical boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def _frozen(a, ndim):
    arr = np.array(a, dtype=np.float64, copy=True)
    if arr.ndim != ndim or not arr.size or not np.isfinite(arr).all():
        raise ValueError("finite nonempty array required")
    # Bytes-backed ndarray cannot have its write flag re-enabled by callers.
    return np.frombuffer(arr.tobytes(), dtype=np.float64).reshape(arr.shape)


@dataclass(frozen=True)
class SourcePin:
    source: str
    version: str

    def __post_init__(self):
        if not isinstance(self.source, str) or not self.source or not isinstance(self.version, str) or not self.version:
            raise ValueError("source identity and version required")


@dataclass(frozen=True)
class Region:
    """Closed oriented region lo <= A x <= hi, in a named chart.

    Constraints are geometry only. Pin versions must be checked against an
    authoritative HKB view by the caller, not taken from self-authored data.
    """
    chart: str
    a: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    pins: tuple[SourcePin, ...]

    def __post_init__(self):
        a, lo, hi = _frozen(self.a, 2), _frozen(self.lo, 1), _frozen(self.hi, 1)
        if not self.chart or a.shape[0] != lo.size or lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("incompatible region")
        if not self.pins or not all(isinstance(p, SourcePin) for p in self.pins):
            raise ValueError("source pins required")
        pins = tuple(sorted(set(self.pins), key=lambda p: (p.source, p.version)))
        if len({p.source for p in pins}) != len(pins):
            raise ValueError("conflicting source versions")
        object.__setattr__(self, 'a', a)
        object.__setattr__(self, 'lo', lo)
        object.__setattr__(self, 'hi', hi)
        object.__setattr__(self, 'pins', pins)

    @property
    def dim(self):
        return self.a.shape[1]

    def reorient(self, target: str, rotation, shift):
        """Push forward under x' = R x + t, requiring a true isometry.

        The constraints are transformed, not approximated by a new axis-aligned
        enclosing box. Source identities and HKB geometry remain unchanged.
        """
        r, t = _frozen(rotation, 2), _frozen(shift, 1)
        if r.shape != (self.dim, self.dim) or t.shape != (self.dim,) or not np.allclose(r.T @ r, np.eye(self.dim), rtol=0, atol=1e-10):
            raise ValueError("non-isometric or incompatible chart transform")
        aa = self.a @ r.T
        offset = aa @ t
        return Region(target, aa, self.lo + offset, self.hi + offset, self.pins)

    def intersect(self, other):
        if self.chart != other.chart or self.dim != other.dim:
            raise ValueError("align charts first")
        return Region(self.chart, np.vstack((self.a, other.a)), np.r_[self.lo, other.lo], np.r_[self.hi, other.hi], self.pins + other.pins)

    def membership(self, x, *, tolerance=1e-10):
        """Tri-state membership: 1 inside, -1 outside, 0 boundary/ambiguous.

        Conservative numerical band relative to calculation scale; no claim
        that floating-point results are exact real arithmetic certificates.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.dim or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        if not 0 <= tolerance <= 1e-4 or not np.isfinite(tolerance):
            raise ValueError("invalid tolerance")
        with np.errstate(over='ignore', invalid='ignore'):
            z = x @ self.a.T
            scale = np.abs(x) @ np.abs(self.a).T + np.maximum(np.abs(self.lo), np.abs(self.hi))
            margin = tolerance * np.maximum(1., scale)
            valid = np.isfinite(z).all(axis=1) & np.isfinite(margin).all(axis=1)
            outside = ((z < self.lo-margin) | (z > self.hi+margin)).any(axis=1) & valid
            inside = ((z > self.lo+margin) & (z < self.hi-margin)).all(axis=1) & valid
        return np.where(outside, -1, np.where(inside, 1, 0)).astype(np.int8)


@dataclass(frozen=True)
class QueryRegion:
    """A positive region with zero or more explicit exclusion regions."""
    positive: Region
    exclusions: tuple[Region, ...] = ()

    def __post_init__(self):
        if not isinstance(self.positive, Region):
            raise ValueError("positive region required")
        xs = tuple(self.exclusions)
        if not all(isinstance(r, Region) and r.chart == self.positive.chart and r.dim == self.positive.dim for r in xs):
            raise ValueError("mismatched exclusion chart")
        object.__setattr__(self, 'exclusions', xs)
        pins = self.pins
        if len({p.source for p in pins}) != len(pins):
            raise ValueError("conflicting source versions")

    @property
    def pins(self):
        return tuple(sorted(set(p for r in (self.positive,) + self.exclusions for p in r.pins), key=lambda p: (p.source, p.version)))

    def evaluate(self, x, *, chart: str, source_versions: Mapping[str, str], tolerance=1e-10):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.positive.dim or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        if chart != self.positive.chart or any(source_versions.get(p.source) != p.version for p in self.pins):
            raise ValueError("foreign chart or stale source")
        state = self.positive.membership(x, tolerance=tolerance)
        # A AND NOT B in ternary logic; no unknown region is treated as truth.
        for exclusion in self.exclusions:
            neg = -exclusion.membership(x, tolerance=tolerance)
            state = np.minimum(state, neg)
        return state

    def evaluate_progressive(self, x, *, chart: str, source_versions: Mapping[str,str], order=None, tolerance=1e-10):
        """Equivalent tri-state result with early rejection of excluded rows.

        Order may be selected on independent calibration data only. Counts
        are logical row/constraint dot products, not physical HKB calls.
        Every source is qualified even if an earlier constraint rejects all.
        """
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.positive.dim or not np.isfinite(x).all():
            raise ValueError("invalid candidate matrix")
        if chart != self.positive.chart or any(source_versions.get(p.source) != p.version for p in self.pins):
            raise ValueError("foreign chart or stale source")
        regions = (self.positive,) + self.exclusions
        order = tuple(range(len(regions))) if order is None else tuple(order)
        if len(order)!=len(regions) or set(order)!=set(range(len(regions))) or any(type(i) is not int for i in order):
            raise ValueError("invalid order")
        state = np.ones(len(x), dtype=np.int8)
        work = 0
        for i in order:
            live = np.flatnonzero(state != -1)
            if not len(live): break
            region = regions[i]
            values = region.membership(x[live], tolerance=tolerance)
            state[live] = np.minimum(state[live], values if i == 0 else -values)
            work += len(live)*len(region.lo)
        return state, work

    def calibrate_order(self, calibration, *, chart: str, source_versions: Mapping[str,str], tolerance=1e-10):
        """Cheap deterministic cost-aware order from separate calibration rows."""
        calibration = np.asarray(calibration, dtype=np.float64)
        self.evaluate(calibration, chart=chart, source_versions=source_versions, tolerance=tolerance)
        if not len(calibration): raise ValueError('empty calibration')
        costs=[]
        for i,r in enumerate((self.positive,)+self.exclusions):
            states=r.membership(calibration, tolerance=tolerance)
            reject=(states == (-1 if i==0 else 1)).mean()
            costs.append((-reject/len(r.lo),i))
        return tuple(i for _,i in sorted(costs))
