"""Learned directed HMCE microzones. Packed format contains no entity identifiers."""

from __future__ import annotations

import struct
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..hmce.schema import LABELS
from ..microfield.geometry import VERTICES
from .contract import name, require

# Row i of T is the affine basis for vertex i of Microfield 01.
_T = np.column_stack((np.ones(3), VERTICES))
_INV = np.linalg.inv(_T)
_DOTS = VERTICES @ VERTICES.T
# Positive turn from i to i+1, in the existing clockwise vertex order.
_TURNS = np.outer(VERTICES[:, 1], VERTICES[:, 0]) - np.outer(
    VERTICES[:, 0], VERTICES[:, 1]
)
_SHIFT = (np.arange(3)[None, :] - np.arange(3)[:, None]) % 3
FORMATS = {
    "mean128": (2, "<f4"),
    "turn256": (4, "<f4"),
    "joint512": (8, "<f4"),
    "half512": (8, "<f2"),
    "table8": (8, "<f4"),
    "table9": (9, "<f4"),
}


def _simplex(v):
    clipped = np.maximum(0.0, v)
    total = clipped.sum()
    require(np.isfinite(total) and total > 0, "empty distribution")
    return clipped / total


def _bary(point):
    return _simplex(np.r_[1.0, point] @ _INV)


def project(joint, codec):
    """The input is one joint distribution of co-observed ordered endpoints."""
    j = np.asarray(joint, dtype=np.float64)
    require(
        j.shape == (3, 3)
        and np.isfinite(j).all()
        and j.min() >= 0
        and abs(float(j.sum()) - 1.0) <= 1e-10,
        "joint probability required",
    )
    require(codec in FORMATS, "unknown chart encoding")
    if codec.startswith("table"):
        return j.ravel()[: FORMATS[codec][0]]
    x, y = j.sum(1) @ VERTICES, j.sum(0) @ VERTICES
    if codec == "mean128":
        return y
    if codec == "turn256":
        return np.r_[x, (j * _DOTS).sum(), (j * _TURNS).sum()]
    return np.r_[x, y, (VERTICES.T @ j @ VERTICES).ravel()]


def reconstruct(values, codec):
    """Return a 3×3 estimate. 256 assumes an input-independent rotation law."""
    require(codec in FORMATS, "unknown chart encoding")
    v = np.asarray(values, dtype=np.float64)
    require(v.shape == (FORMATS[codec][0],) and np.isfinite(v).all(), "bad coordinates")
    if codec == "mean128":
        return np.tile(_bary(v) / 3.0, (3, 1))
    if codec == "turn256":
        stay = (1 + 2 * v[2]) / 3
        fwd = (1 - stay) / 2 + v[3] / np.sqrt(3)
        shift = _simplex(np.array([stay, fwd, 1 - stay - fwd]))
        return _bary(v[:2])[:, None] * shift[_SHIFT]
    if codec.startswith("table"):
        j = v if codec == "table9" else np.r_[v, 1.0 - v.sum()]
        return _simplex(j.reshape(3, 3))
    m = np.empty((3, 3))
    m[0, 0], m[1:, 0], m[0, 1:], m[1:, 1:] = 1.0, v[:2], v[2:4], v[4:].reshape(2, 2)
    return _simplex(_INV.T @ m @ _INV)


@dataclass(frozen=True)
class Chart:
    """One typed context. Mask + ascending rows of (support, endpoint bits, coordinates)."""

    codec: str
    payload: bytes

    @property
    def width(self):
        if self.codec in ("adaptive", "guarded"):
            return 256 + 4 * self.wide.bit_count()
        return 64 * FORMATS[self.codec][0]

    @property
    def mask(self):
        return int.from_bytes(self.payload[:8], "little")

    @property
    def wide(self):
        if self.codec in ("adaptive", "guarded"):
            return int.from_bytes(self.payload[8:16], "little")
        return 0

    @property
    def full(self):
        if self.codec == "guarded":
            return int.from_bytes(self.payload[16:24], "little")
        return 0

    def _offset(self, index):
        older = (1 << index) - 1
        count = (self.mask & older).bit_count()
        if self.codec == "guarded":
            # 3 bytes support and 8, 16 or 32 bytes of coordinates.
            return (
                24
                + 11 * count
                + 8 * (self.wide & older).bit_count()
                + 16 * (self.full & older).bit_count()
            )
        if self.codec == "adaptive":
            return 16 + 19 * count + 16 * (self.wide & older).bit_count()
        n, dtype = FORMATS[self.codec]
        return 8 + count * (3 + n * np.dtype(dtype).itemsize)

    def __post_init__(self):
        require(
            (self.codec in FORMATS or self.codec in ("adaptive", "guarded"))
            and type(self.payload) is bytes
            and not (self.wide & ~self.mask)
            and not (self.full & ~self.wide)
            and len(self.payload) == self._offset(64),
            "bad chart length",
        )

    def row(self, i):
        require(type(i) is int and 0 <= i < 64, "facet index")
        bit = 1 << i
        if not self.mask & bit:
            return None
        pos = self._offset(i)
        groups, seen = struct.unpack_from("<HB", self.payload, pos)
        codec = self.codec
        if codec in ("adaptive", "guarded"):
            codec = "joint512" if self.wide & bit else "turn256"
        n, dtype = FORMATS[codec]
        if self.codec == "guarded" and not self.full & bit:
            dtype = "<f2"
        data = np.frombuffer(self.payload, dtype, n, pos + 3)
        return groups, seen, reconstruct(data, codec)

    def predict(self, micro, *, reverse=False):
        """Learned per-facet prediction with no extrapolation to unseen input vertices."""
        if reverse and self.codec == "mean128":
            return ()
        result = []
        for i, weights in micro:
            row = self.row(i)
            if row is None:
                continue
            support, seen, table = row
            if reverse:
                table, seen = table.T, seen >> 3
            if any(w and not seen & (1 << k) for k, w in enumerate(weights)):
                continue
            den = table.sum(1)
            # Tiny mass cannot be distinguished reliably from coordinate round-off.
            eps = 2e-3 if self.codec == "half512" else 1e-6
            if any(w and den[k] < eps for k, w in enumerate(weights)):
                continue
            p = np.divide(
                table, den[:, None], out=np.zeros_like(table), where=den[:, None] > 0
            )
            out = _simplex(np.asarray(weights) @ p)
            result.append((LABELS[i], tuple(map(float, out)), support))
        return tuple(result)


def _compact_enough(j):
    """Admit four coordinates only after checking BOTH conditional directions.

    A small joint error can erase a rare transition. Audit the stored FP32
    approximation, not the pre-quantization transform.
    """
    alt = reconstruct(project(j, "turn256").astype("<f4"), "turn256")
    if np.max(np.abs(j - alt)) > 2e-6:
        return False
    for true, approx in ((j, alt), (j.T, alt.T)):
        for t, a in zip(true, approx, strict=True):
            if t.sum() > 0 and (
                a.sum() < 1e-6 or np.max(np.abs(t / t.sum() - a / a.sum())) > 1e-4
            ):
                return False
    return True


def _eligible_half(j, local):
    """Check approximation and the winning vertex set on each supported row
    and column. Arbitrarily close off-vertex mixture ties remain possible.
    """
    alt = reconstruct(project(j, local).astype("<f2"), local)
    if np.max(np.abs(j - alt)) > 2e-4:
        return False
    for true, approx in ((j, alt), (j.T, alt.T)):
        for t, a in zip(true, approx, strict=True):
            if t.sum() == 0:
                continue
            if min(t.sum(), a.sum()) < 2e-3:
                return False
            t, a = t / t.sum(), a / a.sum()
            if np.max(np.abs(t - a)) > 5e-4 or not np.array_equal(
                t.max() - t <= 1e-5, a.max() - a <= 1e-5
            ):
                return False
    return True


def pack(tables, codec):
    """Pack only supported facets. Missing remains distinct from true centroid."""
    if codec == "certified":
        from .certificate import CertifiedChart

        return CertifiedChart.build(pack(tables, "joint512"), pack(tables, "guarded"))
    require(codec in FORMATS or codec in ("adaptive", "guarded"), "unknown codec")
    mask = wide = full = 0
    data = bytearray()
    for i, (support, j) in sorted(tables.items()):
        require(
            type(i) is int
            and 0 <= i < 64
            and type(support) is int
            and 0 < support <= 65535,
            "invalid support",
        )
        mask |= 1 << i
        local = codec
        if codec == "adaptive":
            local = "turn256" if _compact_enough(j) else "joint512"
            if local == "joint512":
                wide |= 1 << i
        if codec == "guarded":
            if _eligible_half(j, "turn256"):
                local = "turn256"
            else:
                local = "joint512"
                wide |= 1 << i
                if not _eligible_half(j, "joint512"):
                    full |= 1 << i
        v = project(j, local)
        seen = sum(1 << k for k, z in enumerate(np.r_[j.sum(1), j.sum(0)]) if z > 0)
        data.extend(struct.pack("<HB", support, seen))
        dtype = (
            "<f2" if codec == "guarded" and not full & (1 << i) else FORMATS[local][1]
        )
        data.extend(v.astype(dtype).tobytes())
    header = mask.to_bytes(8, "little")
    if codec in ("adaptive", "guarded"):
        header += wide.to_bytes(8, "little")
    if codec == "guarded":
        header += full.to_bytes(8, "little")
    return Chart(codec, header + data)


def fit(observations, codec="joint512", min_groups=2):
    """Average within occurrence, then group, then across groups per facet.

    A pair of soft annotations contributes their outer product within one
    occurrence. Unobserved intra-occurrence covariance cannot be recovered.
    """
    require(type(min_groups) is int and 1 <= min_groups <= 64, "group threshold")
    pairs = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    for group, occurrence, before, after in observations:
        name(group)
        name(occurrence)
        right = dict(after)
        for i, x in before:
            if i in right:
                pairs[i][group][occurrence].add((x, right[i]))
    tables = {}
    for i, groups in pairs.items():
        if len(groups) < min_groups:
            continue
        means = []
        for group, events in sorted(groups.items()):
            samples = []
            for _, unique in sorted(events.items()):
                samples.append(
                    np.mean([np.outer(x, y) for x, y in sorted(unique)], axis=0)
                )
            means.append(np.mean(samples, axis=0))
        tables[i] = len(means), np.mean(means, axis=0)
    return pack(tables, codec)
