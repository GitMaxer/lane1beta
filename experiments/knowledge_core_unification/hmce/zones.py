"""Experimental HMCE microzones. Co-observations are distinct from independent groups."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

from ..microfield.geometry import VERTICES, Microfield
from .discovery import frozen
from .schema import _ref

MODES = (
    "scalar",
    "reference",
    "triangle",
    "shaped",
    "five",
    "nine",
    "regional",
    "adaptive",
    "compact",
    "scaled",
    "projected",
    "covariant",
)


def _freeze(a):
    x = np.ascontiguousarray(a)
    return np.frombuffer(x.tobytes(), dtype=x.dtype).reshape(x.shape)


# Every successor remains within its HMCE axis. Direction and slot are significant.
NEXT = _freeze(np.roll(np.arange(64, dtype=np.uint8).reshape(8, 8), -1, axis=1).ravel())


def _cycle(neighbors):
    if neighbors is None or neighbors is NEXT:
        return NEXT
    n = np.asarray(neighbors)
    if (
        n.shape != (64,)
        or n.dtype.kind not in "iu"
        or not np.array_equal(n // 8, np.arange(64) // 8)
    ):
        raise ValueError("one successor within the same axis required")
    start = np.arange(0, 64, 8)
    current = start
    for step in range(1, 9):
        current = n[current]
        if np.any((current == start) != (step == 8)):
            raise ValueError("each axis requires one eight-cycle")
    return NEXT if np.array_equal(n, NEXT) else _freeze(n.astype(np.uint8))


def _hat(x, n):
    t = (x + 1) * ((n - 1) / 2)
    return np.maximum(0.0, 1.0 - np.abs(t[..., None] - np.arange(n)))


@lru_cache(maxsize=4)
def _reduce(n):
    return frozen(_hat(np.linspace(-1, 1, 9), n))


def _window(values, known):
    x, m = map(np.asarray, (values, known))
    if (
        x.ndim != 2
        or x.shape[1] != 64
        or not 1 <= len(x) <= 256
        or m.shape != x.shape
        or m.dtype != np.bool_
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or np.any(x[~m] != 0)
        or np.any(x < -1)
        or np.any(x > 1)
    ):
        raise ValueError("masked signed [ticks,64] input required")
    x = x.astype(float)
    p = _hat(x, 9) * m[..., None]
    return p, m


def _moments(points, m, neighbors):
    pair = m & m[:, neighbors]
    count = pair.sum(0)
    denom = np.maximum(1, count)[:, None]
    moments = (points[..., :, :, None] * points[..., neighbors, None, :]).reshape(
        -1, 64, 4
    ).sum(0) / denom
    # Both endpoints must use the same time mask, even under asymmetric loss.
    left = (points * pair[..., None]).sum(0) / denom
    right = (points[:, neighbors] * pair[..., None]).sum(0) / denom
    cov = moments - (left[:, :, None] * right[:, None, :]).reshape(64, 4)
    cov[count < 2] = 0
    return moments, count > 0, cov, count > 1


@dataclass(frozen=True, eq=False)
class Zones:
    """A window. Mass 0 means unobserved, including for the regional terms."""

    local: np.ndarray
    links: np.ndarray
    paired: np.ndarray
    covariance: np.ndarray | None = None
    repeated: np.ndarray | None = None
    neighbors: np.ndarray | None = None

    def __post_init__(self):
        object.__setattr__(self, "neighbors", _cycle(self.neighbors))
        a, b, m = map(np.asarray, (self.local, self.links, self.paired))
        if (
            a.shape != (64, 9)
            or b.shape != (64, 4)
            or m.shape != (64,)
            or m.dtype != np.bool_
            or any(
                t.dtype.kind not in "iuf" or not np.isfinite(t).all() for t in (a, b)
            )
        ):
            raise ValueError("64 distributions, pair moments and boolean mask required")
        p = a.astype(float)
        known = p.sum(1) > 0
        if (
            np.any(p < 0)
            or np.any(p > 1 + 1e-10)
            or np.any(np.abs(p[known].sum(1) - 1) > 1e-10)
            or np.any(m & ~(known & known[self.neighbors]))
            or np.any(b[~m] != 0)
            or np.any(np.abs(b.astype(float)) > 1 + 1e-10)
            or np.any(np.linalg.norm(b, axis=1) > 1 + 1e-10)
        ):
            raise ValueError("invalid zone weights, hidden pair or missing endpoint")
        cov, repeated = self.covariance, self.repeated
        if cov is None and repeated is None:
            cov, repeated = np.zeros_like(b), np.zeros_like(m)
        cov, repeated = np.asarray(cov), np.asarray(repeated)
        if (
            cov.shape != b.shape
            or cov.dtype.kind not in "iuf"
            or repeated.shape != m.shape
            or repeated.dtype != np.bool_
            or np.any(repeated & ~m)
            or not np.isfinite(cov).all()
            or np.any(cov[~repeated] != 0)
            or np.any(np.linalg.norm(cov, axis=1) > 1 + 1e-10)
        ):
            raise ValueError("covariance requires repeated co-observation")
        object.__setattr__(self, "covariance", frozen(cov))
        object.__setattr__(self, "repeated", _freeze(repeated))
        object.__setattr__(self, "local", frozen(p))
        object.__setattr__(self, "links", frozen(b))
        object.__setattr__(self, "paired", _freeze(m))

    @property
    def known(self):
        return self.local.sum(1) > 0

    @classmethod
    def from_field(cls, field):
        if type(field) is not Microfield:
            raise TypeError("Microfield required")
        local = np.zeros((64, 9))
        # Equilateral barycentric inverse. A marginal carries no joint witness.
        w = np.maximum(0.0, (1 + 2 * field.points[field.known] @ VERTICES.T) / 3)
        local[np.ix_(field.known, [0, 4, 8])] = w / w.sum(axis=1, keepdims=True)
        return cls(local, np.zeros((64, 4)), np.zeros(64, bool))

    @classmethod
    def observe(cls, values, known, *, neighbors=None):
        neighbors = _cycle(neighbors)
        p, m = _window(values, known)
        points = (p @ _reduce(3)) @ VERTICES
        return cls(
            p.sum(0) / np.maximum(1, m.sum(0))[:, None],
            *_moments(points, m, neighbors),
            neighbors,
        )

    def microfield(self):
        return Microfield(self.local @ _reduce(3) @ VERTICES, self.known)


QUANTA = {2: 254, 3: 21, 5: 6, 9: 3}


@lru_cache(maxsize=4)
def _table(n):
    """Integer lattice counts. Reserve token 255 for missing observations."""
    q = QUANTA[n]
    if n == 2:
        a = np.arange(q + 1, dtype=np.uint8)
        return _freeze(np.stack((q - a, a), axis=1))
    return _freeze(
        np.array(
            [
                np.bincount(v, minlength=n)
                for v in combinations_with_replacement(range(n), q)
            ],
            dtype=np.uint8,
        )
    )


def _pack(p, n):
    flat = p.reshape(-1, n)
    table = _table(n) / QUANTA[n]
    # Chunk the nearest lattice search. Avoid a candidate × facet × codebook cube.
    out = np.full(len(flat), 255, np.uint8)
    valid = np.flatnonzero(flat.sum(1) > 0)
    bias = np.sum(table**2, axis=1)
    for start in range(0, len(valid), 1024):
        ids = valid[start : start + 1024]
        out[ids] = np.argmax(2 * flat[ids] @ table.T - bias, axis=1)
    return out.reshape(p.shape[:-1])


def _quality(rows, known, means, valid, ids, penalty=1.0):
    # Signal minus within-candidate scatter. Require independent group support.
    centers = means.sum(0) / np.maximum(valid.sum(0), 1)[:, None]
    signal = (((means - centers) ** 2) * valid[..., None]).sum(0) / np.maximum(
        valid.sum(0), 1
    )[:, None]
    use = known & valid[ids]
    noise = (((rows - means[ids]) ** 2) * use[..., None]).sum(0) / np.maximum(
        use.sum(0), 1
    )[:, None]
    return np.where(
        (valid.sum(0) >= 2)[:, None], np.maximum(0.0, signal - penalty * noise), 0.0
    )


def _average(values, known, ids, size):
    sums = np.zeros((size, *values.shape[1:]))
    count = np.zeros((size, 64), int)
    np.add.at(sums, ids, values)
    np.add.at(count, ids, known)
    valid = count >= 2
    means = sums / np.maximum(count, 1)[..., None]
    means[~valid] = 0
    return means, valid


@dataclass(frozen=True, eq=False)
class Navigation:
    status: str
    ranking: tuple
    # Signed per-facet support in fixed candidate order, never sorted into a label.
    evidence: np.ndarray

    @property
    def execution_permitted(self):
        return False

    @property
    def winner(self):
        return self.ranking[0][0] if self.status == "candidate" else None


class ZoneBank:
    """Shared chart per bank. Each candidate gets a byte per facet plus any link terms."""

    def __init__(self, observations, mode="adaptive"):
        if (
            mode not in MODES
            or type(observations) is not tuple
            or not 2 <= len(observations) <= 4096
        ):
            raise ValueError(
                "bounded labelled training groups and known chart required"
            )
        groups = set()
        for name, group, field in observations:
            _ref(name)
            _ref(group)
            if type(field) is not Zones or group in groups:
                raise ValueError("one independent window per group required")
            groups.add(group)
        self.neighbors = next(
            (t[2].neighbors for t in observations if t[2].paired.any()), NEXT
        )
        if any(not self._compatible(t[2]) for t in observations):
            raise ValueError("training windows use different neighbors")
        self.names = tuple(sorted({t[0] for t in observations}))
        index = {name: i for i, name in enumerate(self.names)}
        ids = np.array([index[t[0]] for t in observations])
        size = len(index)
        p = np.stack([t[2].local for t in observations])
        known = p.sum(2) > 0
        centers, valid = _average(p, known, ids, size)
        self.mode = mode
        links, paired = self._observations([t[2] for t in observations])
        joint, supported = _average(links, paired, ids, size)
        n = {"scalar": 2, "triangle": 3, "shaped": 3, "reference": 3, "nine": 9}.get(
            mode, 5
        )
        slots = np.full(64, n, dtype=np.uint8)
        pair_slots = np.full(64, mode == "regional", bool)
        self.aspect = None
        if mode == "shaped":
            q = _quality(
                p @ _reduce(3) @ VERTICES,
                known,
                centers @ _reduce(3) @ VERTICES,
                valid,
                ids,
            )
            # Stretch height v. base, preserving area.
            self.aspect = _freeze(
                np.clip(((0.01 + q[:, 1]) / (0.01 + q[:, 0])) ** 0.25, 0.5, 2.0).astype(
                    np.float32
                )
            )
        self.projection = None
        if mode in ("adaptive", "compact", "scaled", "projected", "covariant"):

            def merit(k):
                return (
                    _quality(
                        p @ _reduce(k), known, centers @ _reduce(k), valid, ids
                    ).sum(1)
                    / 2
                )

            fine = merit(9) - merit(5)
            sensitive = mode in ("scaled", "projected", "covariant")
            scores = _quality(
                links, paired, joint, supported, ids, 4.0 if sensitive else 1.0
            )
            pair = (
                scores.max(1) if mode in ("projected", "covariant") else scores.sum(1)
            ) / 4
            pair_slots = (pair > (0.001 if sensitive else 0.02)) & (pair > fine)
            if mode in ("projected", "covariant"):
                self.projection = _freeze(scores[pair_slots].argmax(1).astype(np.uint8))
            slots[(fine > 0.02) & ~pair_slots] = 9
        self.slots = _freeze(slots)
        self.pair_slots = _freeze(pair_slots)
        self.reference = None
        if mode == "reference":
            self.reference = _freeze(
                (centers @ _reduce(3) @ VERTICES).astype(np.float32)
            )
            self.codes = _freeze(np.packbits(valid, axis=1))
        else:
            codes = np.full((size, 64), 255, np.uint8)
            for k in np.unique(slots):
                mask = slots == k
                codes[:, mask] = _pack(centers[:, mask] @ _reduce(int(k)), int(k))
            self.codes = _freeze(codes)
        # -128 signals an unavailable pair, including two unpaired known marginals.
        narrow = np.rint(127 * joint[:, pair_slots]).astype(np.int8)
        narrow[~supported[:, pair_slots]] = -128
        self.scale = None
        if mode == "scaled":
            peak = np.max(np.abs(joint[:, pair_slots]), axis=(0, 2))
            self.scale = _freeze(np.maximum(1, np.rint(255 * peak)).astype(np.uint8))
        if mode in ("compact", "scaled"):
            # 3^4 = 81 legal bytes. No observed pair can decode as missing.
            trits = (
                np.rint(joint[:, pair_slots] / self._unit()).clip(-1, 1).astype(int) + 1
            )
            codes = (trits @ np.array([1, 3, 9, 27])).astype(np.uint8)
            codes[~supported[:, pair_slots]] = 255
            self.pairs = _freeze(codes)
        elif self.projection is not None:
            self.pairs = _freeze(
                narrow[:, np.arange(len(self.projection)), self.projection]
            )
        else:
            self.pairs = _freeze(narrow)

    def observe(self, values, known):
        """Encode a raw window against this bank's fitted topology."""
        return Zones.observe(values, known, neighbors=self.neighbors)

    def _compatible(self, q):
        return (
            q.neighbors is self.neighbors
            or np.array_equal(q.neighbors, self.neighbors)
            or not q.paired.any()
        )

    def _observations(self, queries):
        if self.mode == "covariant":
            return np.stack([q.covariance for q in queries]), np.stack(
                [q.repeated for q in queries]
            )
        return np.stack([q.links for q in queries]), np.stack(
            [q.paired for q in queries]
        )

    def _unit(self):
        return 0.75 if self.scale is None else self.scale[None, :, None] / 255.0

    def _links(self):
        if self.mode in ("compact", "scaled"):
            valid = self.pairs != 255
            values = (
                self.pairs[..., None] // np.array([1, 3, 9, 27]) % 3 - 1
            ) * self._unit()
        elif self.projection is not None:
            valid = self.pairs != -128
            values = self.pairs[..., None] / 127.0
        else:
            valid = self.pairs[:, :, 0] != -128
            values = self.pairs / 127.0
        return np.where(valid[..., None], values, 0.0), valid

    @property
    def width(self):
        per_link = 4 if self.projection is None else 1
        return int((self.slots - 1).sum() + per_link * self.pair_slots.sum())

    @property
    def storage(self):
        return {
            "payload": self.codes.nbytes
            + self.pairs.nbytes
            + (0 if self.reference is None else self.reference.nbytes),
            "layout": self.slots.nbytes
            + self.pair_slots.nbytes
            + (0 if self.neighbors is NEXT else self.neighbors.nbytes)
            + (0 if self.scale is None else self.scale.nbytes)
            + (0 if self.projection is None else self.projection.nbytes)
            + (0 if self.aspect is None else self.aspect.nbytes),
            "tables": 0
            if self.reference is not None
            else sum(_table(int(n)).nbytes for n in np.unique(self.slots)),
        }

    def expand(self):
        """Independent coordinates and aligned validity mask in facet-major order."""
        coordinates = []
        masks = []
        links, paired = self._links()
        j = 0
        for i, k in enumerate(self.slots):
            if self.reference is None:
                ids = self.codes[:, i]
                valid = ids != 255
                points = _table(int(k))[np.where(valid, ids, 0), :-1] / QUANTA[int(k)]
            else:
                points = self.reference[:, i]
                valid = np.unpackbits(self.codes, axis=1)[:, i].astype(bool)
            coordinates.append(np.where(valid[:, None], points, 0.0))
            masks.append(np.broadcast_to(valid[:, None], points.shape))
            if self.pair_slots[i]:
                coordinates.append(links[:, j])
                masks.append(np.broadcast_to(paired[:, j, None], links[:, j].shape))
                j += 1
        return frozen(np.hstack(coordinates)), _freeze(np.hstack(masks))

    def _distances(self, queries):
        """Decode prototypes once per block. Axes are query, candidate, facet."""
        local = np.stack([q.local for q in queries])
        known = local.sum(2) > 0
        if self.reference is not None:
            valid = np.unpackbits(self.codes, axis=1).astype(bool) & known[:, None]
            diff = self.reference - (local @ _reduce(3) @ VERTICES)[:, None]
            d = (diff**2).sum(-1) / 3
        else:
            valid = (self.codes != 255) & known[:, None]
            d = np.zeros(valid.shape)
            for n in np.unique(self.slots):
                mask = self.slots == n
                k = int(n)
                ids = self.codes[:, mask]
                points = _table(k)[np.where(ids == 255, 0, ids)] / QUANTA[k]
                diff = points - (local[:, mask] @ _reduce(k))[:, None]
                if self.aspect is None:
                    d[..., mask] = 0.5 * np.square(diff).sum(-1)
                else:
                    xy = diff @ VERTICES
                    h = self.aspect[mask]
                    d[..., mask] = ((xy[..., 0] / h) ** 2 + (xy[..., 1] * h) ** 2) / 3
        if self.pairs.shape[1]:
            idx = self.pair_slots
            values, paired = self._links()
            moments, observed = self._observations(queries)
            present = observed[:, None, idx]
            active = paired & present
            inputs = moments[:, None, idx]
            if self.projection is not None:
                inputs = np.take_along_axis(
                    inputs, self.projection[None, None, :, None], axis=-1
                )
            extra = np.sum((values - inputs) ** 2, axis=-1) / 4
            d[..., idx] = np.where(active, 0.5 * (d[..., idx] + extra), d[..., idx])
            # If a query supplies a joint witness, an absent joint is not a match.
            valid[..., idx] &= active | ~present
        return d, valid, known

    def read(self, query, cue64, *, min_coverage=0.5):
        return self.read_many(
            (query,), np.asarray(cue64)[None], min_coverage=min_coverage
        )[0]

    def read_many(self, queries, cues, *, min_coverage=0.5):
        """Rank a bounded batch without a persistent unpacked copy of the bank."""
        if (
            type(queries) is not tuple
            or not 1 <= len(queries) <= 1024
            or len(queries) * len(self.names) > 65536
            or any(type(q) is not Zones or not self._compatible(q) for q in queries)
            or type(min_coverage) not in (int, float)
            or not 0 < min_coverage <= 1
        ):
            raise ValueError("bounded observations and coverage in (0,1] required")
        cues = np.asarray(cues)
        if (
            cues.shape != (len(queries), 64)
            or cues.dtype.kind not in "iuf"
            or not np.isfinite(cues).all()
            or np.any(cues < -1)
            or np.any(cues > 1)
        ):
            raise ValueError("bounded 64D cues required")
        block = min(128, 4096 // len(self.names))
        out = []
        for start in range(0, len(queries), block):
            stop = start + block
            data = self._distances(queries[start:stop])
            out.extend(
                self._rank(*row, min_coverage)
                for row in zip(*data, cues[start:stop], strict=True)
            )
        return tuple(out)

    def _rank(self, d, valid, known, cue, min_coverage):
        weights = 1 + np.abs(cue.astype(float))
        total = np.sum(weights * known)
        mass = (valid * weights).sum(1)
        coverage = mass / total if total else np.zeros(len(mass))
        terms = np.where(valid, d * weights, 0.0) / np.maximum(mass, 1.0)[:, None]
        loss = terms.sum(1)
        select = np.flatnonzero(coverage >= min_coverage)
        ids = select[np.lexsort((loss[select], -coverage[select]))]
        ranking = tuple(
            (self.names[i], float(coverage[i]), float(loss[i])) for i in ids
        )
        evidence = np.zeros_like(terms)
        if len(ids):
            evidence[ids] = terms[ids].mean(0) - terms[ids]
        status = "candidate" if len(ids) else "unknown"
        if (
            len(ids) > 1
            and abs(coverage[ids[0]] - coverage[ids[1]]) < 1e-12
            and abs(loss[ids[0]] - loss[ids[1]]) <= 1e-7
        ):
            status = "ambiguous"
        return Navigation(status, ranking, frozen(evidence))
