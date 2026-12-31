"""HKB-05. Generation-local pruning cells, one byte per known HMCE facet.

Derived from sealed M, without queries, labels, identities or new witnesses.
Cells can exclude pages or suggest a measurement. Only exact hits are returned.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from itertools import combinations

import numpy as np

from .contract import require
from .sealed_read import SealedMemory

_FIXED = 0x33
# Worst-case displacement between two accepted FP64 solves of the same
# immutable page. See ADAPTIVE.md. Ordinals are exact after rounding.
_PAD = 1e-4


def _point(level, p):
    # Equilateral VERTICES in [0,1]^2. Distance scales are 1 and 3/4.
    return (0.5 + 0.5 * (p[2] - p[0]), p[1], level / 63.0)


def _gain(values, limit, ordinal=False):
    """Mean squared distance from an independent empirical draw to each cell.

    Sorted prefix moments evaluate the two tails outside each interval
    without constructing pairwise matrices. Duplicate observations count.
    """
    v = np.sort(values)
    prefix = np.r_[0.0, v.cumsum()]
    squares = np.r_[0.0, (v * v).cumsum()]
    n = len(v)

    def left(x, k):
        return squares[k] - 2 * x * prefix[k] + k * x * x

    scores = [0.0]
    for bits in range(1, limit + 1):
        bins = 1 << bits
        if ordinal:
            stride = 64 // bins
            start = np.rint(v * 63) // stride * stride
            low, high = start / 63, (start + stride - 1) / 63
        else:
            start = np.minimum(bins - 1, np.floor(v * bins))
            low, high = start / bins - _PAD, (start + 1) / bins + _PAD
        below = left(low, v.searchsorted(low))
        above = left(high, n) - left(high, v.searchsorted(high, side="right"))
        scores.append(round(float((below + above).sum()) / (n * n), 14))
    return scores


def _allocate(points):
    if len(points) < 2:
        return _FIXED
    x, y, level = np.asarray(points).T
    gx, gy, gl = _gain(x, 8), _gain(y, 8), _gain(level, 6, True)
    # Learn at the default equal level/triangle weighting. Search bounds
    # remain conservative for every actual query weight in [0,1].
    choices = ((a, 8 - a - c, c) for c in range(7) for a in range(9 - c))
    a, b, _ = max(
        choices,
        key=lambda t: (
            gx[t[0]] + 0.75 * gy[t[1]] + gl[t[2]],
            -sum((k - j) ** 2 for k, j in zip(t, (3, 3, 2), strict=True)),
        ),
    )
    return (a << 4) | b


def _split(layout):
    a, b = layout >> 4, layout & 15
    return a, b, 8 - a - b


def _pack(layout, row):
    _, level, p = row
    a, b, c = _split(layout)
    x, y, _ = _point(level, p)
    ix = min((1 << a) - 1, int(x * (1 << a)))
    iy = min((1 << b) - 1, int(y * (1 << b)))
    return (ix << (b + c)) | (iy << c) | (level >> (6 - c))


def _lookup(layout, level, p, weight):
    """Query-local one-dimensional tables. No data from M except bit counts."""
    x, y, _ = _point(level, p)
    a, b, c = _split(layout)

    def costs(v, bins, scale):
        return [
            scale * max(0.0, k / bins - v - _PAD, v - (k + 1) / bins - _PAD) ** 2
            for k in range(bins)
        ]

    dx = costs(x, 1 << a, 1 - weight)
    dy = costs(y, 1 << b, 0.75 * (1 - weight))
    step = 64 >> c
    dl = [
        weight * (max(0, k - level, level - k - step + 1) / 63.0) ** 2
        for k in range(0, 64, step)
    ]
    return [u + v + w for u in dx for v in dy for w in dl]


def _digest(seal, layout, blocks):
    h = sha256(seal._generation.encode("ascii"))
    h.update(layout)
    for block in blocks:
        h.update(len(block).to_bytes(4, "little"))
        h.update(block)
    return h.digest()


@dataclass(frozen=True)
class AdaptiveIndex:
    """Immutable derived cache. Refit after a quarter of a generation of edits."""

    seal: SealedMemory
    adaptive: bool = True
    previous: InitVar[object] = None
    layout: bytes = field(init=False)
    blocks: tuple = field(init=False, repr=False)
    _pin: bytes = field(init=False, repr=False)
    edits: int = field(init=False)
    reused_pages: int = field(init=False)
    refitted: bool = field(init=False)

    def __post_init__(self, previous):
        s = self.seal
        require(
            type(s) is SealedMemory and type(self.adaptive) is bool, "sealed index mode"
        )
        m = s.memory
        require(
            m.current()
            and m.content_current()
            and m.pages is s._pages
            and m.generation == s._generation
            and m.epoch == s._epoch
            and m.owner._owner.namespace == s._namespace,
            "invalid index source",
        )
        require(previous is None or type(previous) is AdaptiveIndex, "previous index")
        prior = {}
        edits = 0
        if previous is not None:
            old = previous.seal
            if (
                previous.adaptive == self.adaptive
                and previous.intact()
                and old._namespace == s._namespace
                and old.memory.seed == m.seed
                and old.memory.width == m.width
                and old.memory.predicates == m.predicates
            ):
                prior = {
                    id(page): (proof, block)
                    for page, proof, block in zip(
                        old._pages, old._proofs, previous.blocks, strict=True
                    )
                }
                edits = previous.edits
        reuse = {}
        for j, (page, proof) in enumerate(zip(s._pages, s._proofs, strict=True)):
            entry = prior.get(id(page))
            if entry is not None and entry[0] == proof:
                reuse[j] = entry[1]
        edits += max(len(prior), len(s._pages)) - len(reuse)
        refit = self.adaptive and (not prior or 4 * edits >= len(s._pages))
        if refit:
            reuse.clear()
        points = [[] for _ in range(64)]
        blocks = []
        for j, page in enumerate(s._pages):
            if j in reuse:
                blocks.append(reuse[j])
                continue
            fields = page.unbind(m.seed)
            require(fields is not None, "index unbinding failed")
            rows = [r for slot in page.slots for r in fields[slot.key].rows]
            if refit:
                for i, level, p in rows:
                    points[i].append(_point(level, p))
            blocks.append(rows)
        if refit:
            layout = bytes(_allocate(v) for v in points)
        elif self.adaptive:
            layout = previous.layout
        else:
            layout = bytes([_FIXED]) * 64
        blocks = tuple(
            rows if j in reuse else bytes(_pack(layout[r[0]], r) for r in rows)
            for j, rows in enumerate(blocks)
        )
        require(m.current(), "stale index source")
        object.__setattr__(self, "layout", layout)
        object.__setattr__(self, "blocks", blocks)
        object.__setattr__(self, "_pin", _digest(s, layout, blocks))
        object.__setattr__(self, "edits", edits if self.adaptive and not refit else 0)
        object.__setattr__(self, "refitted", refit)
        object.__setattr__(self, "reused_pages", len(reuse))

    def intact(self):
        return (
            type(self.layout) is bytes
            and type(self.blocks) is tuple
            and all(type(b) is bytes for b in self.blocks)
            and self._pin == _digest(self.seal, self.layout, self.blocks)
        )

    def reseal_copy(self, seal):
        return AdaptiveIndex(seal, self.adaptive, self)

    def bounds(self, pages, cue, weight):
        """Refine the coverage bounds, without changing eligibility or budget."""
        costs = {
            i: _lookup(self.layout[i], level, p, weight) for i, level, p in cue.rows
        }
        mask = cue.mask
        for lower, ordinal, page, slots in pages:
            block = self.blocks[ordinal]
            offset = 0
            best = float("inf")
            # Eligible slots preserve page order. Use the existing bit mask
            # to locate each cell, without a second directory of addresses.
            selected = iter(slots)
            target = next(selected)
            for slot in page.slots:
                if slot is target:
                    shared = slot.mask & mask
                    n = shared.bit_count()
                    score = 0.0
                    while shared:
                        bit = shared & -shared
                        pos = offset + (slot.mask & (bit - 1)).bit_count()
                        score += costs[bit.bit_length() - 1][block[pos]]
                        shared ^= bit
                    best = min(best, score / n + 1.0 - n / len(cue.rows))
                    target = next(selected, None)
                    if target is None:
                        break
                offset += slot.mask.bit_count()
            require(target is None, "invalid index selection")
            yield max(lower, best - 1e-10), ordinal, page, slots

    def suggest(self, result, available_mask, level_weight):
        """One undecided facet, never an estimated value or a revised hit.

        Use only a complete tied set, no passed-in identity. This is a
        measurement heuristic, not a guarantee of disambiguation.
        """
        require(
            type(available_mask) is int and 0 <= available_mask < 2**64,
            "64D availability mask",
        )
        require(
            type(level_weight) in (float, int) and 0 <= level_weight <= 1,
            "level weight",
        )
        m = self.seal.memory
        if (
            result.status != "ambiguous"
            or not 2 <= result.tied <= len(result.hits)
            or not available_mask
            or result.generation != m.generation
            or not m.current()
            or not self.intact()
            or not m.content_current()
        ):
            return None
        cells = []
        for hit in result.hits[: result.tied]:
            j = bisect_right(self.seal._starts, hit.address) - 1
            if j < 0:
                return None
            offset = 0
            for slot in self.seal._pages[j].slots:
                if slot.key == hit.address and slot.proof == hit.proof:
                    available_mask &= slot.mask
                    cells.append((slot.mask, self.blocks[j], offset))
                    break
                offset += slot.mask.bit_count()
            else:
                return None
        best = (0.0, 0.0, 0)
        while available_mask:
            bit = available_mask & -available_mask
            i = bit.bit_length() - 1
            codes = [
                block[offset + (mask & (bit - 1)).bit_count()]
                for mask, block, offset in cells
            ]
            gaps = [
                _gap(self.layout[i], x, y, level_weight)
                for x, y in combinations(codes, 2)
            ]
            best = max(best, (min(gaps), sum(gaps), -i))
            available_mask ^= bit
        return -best[2] if best[1] > 0 else None


def _gap(layout, x, y, weight):
    """Lower bound on squared distance between any points in two cells."""
    a, b, c = _split(layout)
    ix = abs((x >> (b + c)) - (y >> (b + c)))
    mask = (1 << b) - 1
    iy = abs(((x >> c) & mask) - ((y >> c) & mask))
    mask = (1 << c) - 1
    il = abs((x & mask) - (y & mask))
    dx = max(0.0, (ix - 1) / (1 << a) - 2 * _PAD)
    dy = max(0.0, (iy - 1) / (1 << b) - 2 * _PAD)
    dl = max(0.0, (il - 1) * (64 >> c) + 1) / 63.0
    return (1 - weight) * (dx * dx + 0.75 * dy * dy) + weight * dl * dl
