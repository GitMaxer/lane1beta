"""Grow a bounded dictionary of unnamed local spaces from ordered observations."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .geometry import unit
from .schema import _number, _ref

MIN_COSINE = 0.60
MIN_GAP = 0.05
MIN_GROUPS = 4
MAX_SPACES = 128
MAX_TRACES = 4096
MAX_STEPS = 16
MAX_NEIGHBORHOOD = 1024


def frozen(a):
    x = np.ascontiguousarray(a, dtype=np.float64)
    return np.frombuffer(x.tobytes(), dtype=np.float64).reshape(x.shape)


@dataclass(frozen=True, eq=False)
class Trace:
    """One independent source group, in acquisition order. No class or relation labels."""

    group: str
    signals: tuple
    weight: float = 1.0

    def __post_init__(self):
        _ref(self.group)
        if type(self.signals) is not tuple or not 1 <= len(self.signals) <= MAX_STEPS:
            raise ValueError("one bounded sequence required")
        w = _number(self.weight, 0, 1)
        if w <= 0:
            raise ValueError("no evidence weight")
        object.__setattr__(self, "weight", w)
        object.__setattr__(self, "signals", tuple(unit(x) for x in self.signals))


def independent(*splits):
    """Reject reuse by provenance and normalized signal, including renamed copies."""
    if (
        any(type(part) is not tuple for part in splits)
        or sum(map(len, splits)) > MAX_TRACES
    ):
        raise ValueError("bounded trace tuples required")
    groups, sequences, prior = set(), set(), set()
    for part in splits:
        current = set()
        for row in part:
            if type(row) is not Trace or row.group in groups:
                raise ValueError("duplicate or invalid source group")
            groups.add(row.group)
            keys = tuple(np.rint(v * 1e10).astype("<i8").tobytes() for v in row.signals)
            if keys in sequences or prior.intersection(keys):
                raise ValueError("replayed physical observation")
            sequences.add(keys)
            current.update(keys)
        prior.update(current)


@dataclass(frozen=True, eq=False)
class Space:
    # IDs are local to a dictionary history. The seed is a receipt, not a feature.
    key: tuple[str, int]
    center: np.ndarray
    basis: np.ndarray
    support: int

    def encode(self, x):
        return unit(x) @ self.basis


@dataclass(frozen=True)
class Membership:
    status: str
    key: tuple[str, int] | None = None
    cosine: float | None = None
    margin: float | None = None


def _nearest(x, centers, keys, threshold=MIN_COSINE):
    if not keys:
        return Membership("empty")
    scores = np.clip(centers @ x, -1, 1)
    i = int(scores.argmax())
    best = float(scores[i])
    margin = best - float(np.partition(scores, -2)[-2]) if len(keys) > 1 else None
    if best < threshold:
        return Membership("novel", None, best, margin)
    if margin is not None and margin < MIN_GAP:
        return Membership("ambiguous", None, best, margin)
    return Membership("member", keys[i], best, margin)


class _Seed:
    def __init__(self):
        self.rows = []
        self.groups = set()
        self.total = np.zeros(64)

    def accept(self, group, x, w):
        # At most one vote per episode per seed. Repetition never creates support.
        if group in self.groups:
            return False
        self.groups.add(group)
        self.rows.append((x, w))
        self.total += w * x
        return True

    def space(self, key):
        center = unit(self.total)
        x = np.stack([v * np.sqrt(w) for v, w in self.rows])
        tangent = x - np.outer(x @ center, center)
        _, singular, vt = np.linalg.svd(tangent, full_matrices=False)
        energy = np.cumsum(singular**2)
        rank = (
            0
            if energy[-1] < 1e-14
            else min(6, 1 + int(np.searchsorted(energy, 0.95 * energy[-1])))
        )
        return Space(key, center, frozen(vt[:rank].T), len(self.groups))


class Dictionary:
    """Streaming spherical clustering with probation, bounded eviction and tie refusal."""

    def __init__(self, traces, *, threshold=MIN_COSINE, neighborhood=False):
        self.threshold = _number(threshold, 0.2, 0.95)
        independent(traces)
        seeds = {}
        centers = np.empty((MAX_SPACES, 64))
        self.ambiguous = self.evicted = self.saturated = self.repeated = (
            self.unconfirmed
        ) = 0
        self.limited = bool(
            neighborhood and sum(len(t.signals) for t in traces) > MAX_NEIGHBORHOOD
        )
        self.neighborhood = bool(neighborhood and not self.limited and traces)
        if self.neighborhood:
            self.threshold = 0.30
            self._install(self._components(traces))
            return
        for trace in traces:
            for tick, x in enumerate(trace.signals):
                keys = tuple(seeds)
                m = _nearest(x, centers[: len(keys)], keys, self.threshold)
                if m.status == "ambiguous":
                    self.ambiguous += 1
                    continue
                if m.key is None:
                    if len(seeds) >= MAX_SPACES:
                        provisional = [
                            k for k, s in seeds.items() if len(s.groups) < MIN_GROUPS
                        ]
                        if not provisional:
                            self.saturated += 1
                            continue
                        old = min(provisional, key=lambda k: len(seeds[k].groups))
                        del seeds[old]
                        i = keys.index(old)
                        centers[i : len(keys) - 1] = centers[i + 1 : len(keys)].copy()
                        self.evicted += 1
                    key = (trace.group, tick)
                    idx = len(seeds)
                    seeds[key] = _Seed()
                else:
                    key = m.key
                    idx = keys.index(key)
                seed = seeds[key]
                if seed.accept(trace.group, x, trace.weight):
                    centers[idx] = unit(seed.total)
                else:
                    self.repeated += 1

        self._install(seeds)

    def _components(self, traces):
        # Sparse reciprocal graph. A lone accidental neighbor cannot join two regions.
        rows = [
            (t.group, i, x, t.weight) for t in traces for i, x in enumerate(t.signals)
        ]
        vectors = np.stack([r[2] for r in rows])
        n = len(rows)
        k = int(np.ceil(np.log2(n)))
        sim = vectors @ vectors.T
        np.fill_diagonal(sim, -1.0)
        nearest = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        nearby = [
            {int(j) for j in js if sim[i, j] >= 0.5} for i, js in enumerate(nearest)
        ]
        adjacency = [[] for _ in rows]
        for i, neighbors in enumerate(nearby):
            for j in neighbors:
                if i < j and i in nearby[j] and len(neighbors & nearby[j]) >= 2:
                    adjacency[i].append(j)
                    adjacency[j].append(i)
        seen = set()
        seeds = {}
        for i in range(n):
            if i in seen:
                continue
            seen.add(i)
            component = [i]
            for a in component:
                for b in adjacency[a]:
                    if b not in seen:
                        component.append(b)
                        seen.add(b)
            seed = _Seed()
            for j in sorted(component):
                group, _, x, w = rows[j]
                if not seed.accept(group, x, w):
                    self.repeated += 1
            if len(seed.groups) < MIN_GROUPS or np.linalg.norm(seed.total) < 1e-10:
                self.unconfirmed += 1
            elif len(seeds) >= MAX_SPACES:
                self.saturated += 1
            else:
                seeds[rows[i][:2]] = seed
        return seeds

    def _install(self, seeds):
        self.spaces = MappingProxyType(
            {k: s.space(k) for k, s in seeds.items() if len(s.groups) >= MIN_GROUPS}
        )
        self.provisional = self.unconfirmed + len(seeds) - len(self.spaces)
        self._keys = tuple(self.spaces)
        self._centers = frozen(
            np.array([s.center for s in self.spaces.values()]).reshape(-1, 64)
        )

        self._floors = {}
        for key, space in self.spaces.items():
            samples = [float(v @ space.center) for v, _ in seeds[key].rows]
            self._floors[key] = max(
                self.threshold,
                min(MIN_COSINE, float(np.quantile(samples, 0.05)) - 0.10),
            )

    def locate(self, signal):
        m = _nearest(unit(signal), self._centers, self._keys, self.threshold)
        if m.key is not None and m.cosine < self._floors[m.key]:
            return Membership("novel", None, m.cosine, m.margin)
        return m

    def _separation(self, traces):
        # Simplified silhouette for spherical centers. Refusals count as zero.
        if len(self.spaces) < 2:
            return 0.0
        values = []
        for t in traces:
            for x in t.signals:
                m = self.locate(x)
                values.append(
                    0.0 if m.key is None else m.margin / (1.0 - m.cosine + m.margin)
                )
        return float(np.mean(values))

    @classmethod
    def select(cls, traces):
        """Learn the growth scale on fit observations only. Preserve the stricter tie."""
        best = cls(traces)
        score = best._separation(traces)
        # A broad cut must not invent structure in diffuse high-dimensional noise.
        for threshold in (0.45, 0.30, 0.20):
            other = cls(traces, threshold=threshold)
            candidate = other._separation(traces)
            if candidate > max(0.35, score) + 1e-8:
                best, score = other, candidate
        return best
