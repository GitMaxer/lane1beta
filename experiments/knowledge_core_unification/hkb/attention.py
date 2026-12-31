"""HKB-06B: one pinned observation, progressively measured against current M.

Only the original 64D point supplies values. No additional Field, target ID
or caller-provided hit is accepted during the loop. A decision is not a fact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np

from ..global_merge.experience_core import ExperienceCore, _current_chart
from ..hmce.vsa2_projector.bridge import adaptive_navigation
from ..hmce.vsa2_projector.resonant_binding import MetabolicState
from ..hmce.vsa2_projector.semantic_atlas import _vec
from ..microfield.geometry import VERTICES
from .content_search import distance
from .contract import encode, integer, name, require
from .lattice import Field

_VERSION = "hkb.attention.v1"
_PAD = 1e-10


def _pin(data):
    return sha256(encode(data)).hexdigest()


@dataclass(frozen=True)
class Sensor:
    """Ordered (HMCE facet, input positions), each using one or four values.

    One value is a normalized scalar. Four are level/63 plus the three
    measured barycentric weights. The caller declares the sensor semantics.
    """

    name: str
    axes: tuple

    def __post_init__(self):
        name(self.name)
        require(
            type(self.axes) is tuple and 1 <= len(self.axes) <= 64,
            "explicit measurement axes",
        )
        last = -1
        for row in self.axes:
            require(type(row) is tuple and len(row) == 2, "facet and input positions")
            i, channels = row
            require(
                type(i) is int
                and last < i < 64
                and type(channels) is tuple
                and len(channels) in (1, 4)
                and all(type(j) is int and 0 <= j < 64 for j in channels)
                and len(set(channels)) == len(channels),
                "ordered typed sensor",
            )
            last = i

    def validate(self, point):
        # Validate even fields that might be skipped by an early certificate.
        for _, channels in self.axes:
            require(all(0 <= point[j] <= 1 for j in channels), "unit sensor range")
            if len(channels) == 4:
                require(
                    abs(sum(point[j] for j in channels[1:]) - 1) <= 1e-12,
                    "invalid measured simplex",
                )

    def measure(self, point, pos):
        i, channels = self.axes[pos]
        t = point[channels[0]]
        if len(channels) == 1:
            # Piecewise-linear interpolation low -> neutral -> high.
            p = (max(0.0, 1 - 2 * t), 1 - abs(2 * t - 1), max(0.0, 2 * t - 1))
        else:
            p = tuple(point[j] for j in channels[1:])
        return i, round(t * 63), p

    def full(self, view64):
        point = _vec(view64)
        self.validate(point)
        return Field(tuple(self.measure(point, i) for i in range(len(self.axes))))


@dataclass(frozen=True)
class Observation:
    source_sha: str
    generation: str
    point: tuple
    pin: str

    def __post_init__(self):
        # Even a manually reconstructed receipt must not retain an alias to
        # mutable caller storage between search and relation transport.
        object.__setattr__(self, "point", _vec(self.point))
        require(
            type(self.pin) is str and type(self.generation) is str, "immutable receipt"
        )


@dataclass(frozen=True)
class Decision:
    status: str
    pin: str
    generation: str
    width: int
    budget: int
    measured: tuple = ()
    decoded_pages: int = 0
    candidate: tuple | None = None
    proof: str | None = None
    early: bool = False
    execution_permitted: bool = field(default=False, init=False)


@dataclass(frozen=True)
class Reader:
    """Opt-in adapter on the shared single-writer experience owner."""

    core: ExperienceCore
    sensor: Sensor
    location: tuple
    predicate: str
    from_role: str
    to_role: str
    seed: int = 9413
    max_width: int = 512
    max_pages: int = 64
    min_coverage: float = 0.5
    max_score: float = 0.4
    min_margin: float = 0.01
    level_weight: float = 0.5

    def __post_init__(self):
        require(
            type(self.core) is ExperienceCore and type(self.sensor) is Sensor,
            "shared owner and sensor required",
        )
        require(type(self.location) is tuple and len(self.location) == 3, "location")
        for value in (*self.location[:2], self.predicate, self.from_role, self.to_role):
            name(value)
        integer(self.location[2])
        require(
            type(self.seed) is int
            and 0 <= self.seed < 2**32
            and type(self.max_width) is int
            and self.max_width in (256, 512)
            and type(self.max_pages) is int
            and 1 <= self.max_pages <= 256,
            "binding and page budget",
        )
        require(
            all(
                type(v) in (float, int) and 0 <= v <= 1
                for v in (
                    self.min_coverage,
                    self.max_score,
                    self.min_margin,
                    self.level_weight,
                )
            ),
            "metric policy",
        )

    def capture(self, view64, source_sha):
        """Freeze at ingress. Keep the expected pin independently of transit."""
        require(
            type(source_sha) is str
            and len(source_sha) == 64
            and all(x in "0123456789abcdef" for x in source_sha),
            "source digest",
        )
        point = _vec(view64)
        self.sensor.validate(point)
        stamp = self.core.digest()
        pin = _pin(
            (
                _VERSION,
                self.sensor.name,
                self.sensor.axes,
                self.location,
                self.predicate,
                self.from_role,
                self.to_role,
                self.seed,
                self.max_width,
                self.max_pages,
                self.min_coverage,
                self.max_score,
                self.min_margin,
                self.level_weight,
                stamp,
                source_sha,
                point,
            )
        )
        return Observation(source_sha, stamp, point, pin)

    def read(self, observation, state, *, expected_pin, order="adaptive",
             certificate="independent"):
        require(
            type(observation) is Observation
            and type(expected_pin) is str
            and order in ("adaptive", "variance", "fixed", "full")
            and certificate in ("independent", "pairwise"),
            "observation, read order and certificate",
        )
        require(
            type(state) is MetabolicState
            and all(
                type(x) in (float, int) and 0 <= x <= 1
                for x in (state.atp_reserve, state.ado_burden)
            ),
            "metabolic state",
        )
        stamp = self.core.digest()
        ceiling = state.ceiling()
        width = min(ceiling, self.max_width)
        n = len(self.sensor.axes)
        budget = n if ceiling == 512 else (n + 1) // 2 if ceiling else 0

        def finish(status, **kw):
            require(stamp == self.core.digest(), "generation changed during attention")
            return Decision(status, expected_pin, stamp, width, budget, **kw)

        if observation.generation != stamp:
            return finish("stale")
        # Work only from the private canonical copy after this check.
        bound = self.capture(observation.point, observation.source_sha)
        if bound.pin != expected_pin or observation.pin != expected_pin:
            return finish("observation_mismatch")
        if not budget or (order == "full" and budget < n):
            return finish("deferred")
        catalog, body, bindings, scope, _ = self.core._active()
        if self.location[0] != scope:
            return finish("wrong_scope_navigation")
        route = adaptive_navigation(catalog, bound.point, self.location[1])[
            "semantic_spaces"
        ]
        if route["status"] != "routed":
            return finish(route["status"])
        if not _current_chart(catalog, body, bindings, route["active"][0]):
            return finish("stale_navigation")
        roles = body.roles.get(self.predicate)
        if not roles or (self.from_role, self.to_role) not in (roles, roles[::-1]):
            return finish("unknown_schema")
        memory = self.core._read_memory(body, ((self.predicate,), width, self.seed))
        if not memory.current() or not memory.content_current():
            return finish("interference")
        return _scan(memory, self, bound.point, order, budget, finish, certificate)


def _scan(memory, reader, point, order, budget, finish, certificate="independent"):
    axes = reader.sensor.axes
    prefix = (*reader.location, reader.predicate, reader.from_role)
    mask = sum(1 << i for i, _ in axes)
    pages = []
    for page in memory.pages:
        slots = [
            s
            for s in page.slots
            if s.key[:5] == prefix and s.key[6] == reader.to_role and s.mask & mask
        ]
        if slots:
            pages.append((page, slots))
            if len(pages) > reader.max_pages:
                return finish("budget")
    entries = []
    decoded = 0
    for page, slots in pages:
        keep = [
            s
            for s in slots
            if (s.mask & mask).bit_count() / len(axes) >= reader.min_coverage
        ]
        if not keep:
            continue
        fields = page.unbind(memory.seed)
        decoded += 1
        if fields is None:
            return finish("interference", decoded_pages=decoded)
        entries.extend((s, fields[s.key]) for s in keep)
    if not entries:
        return finish("unknown", decoded_pages=decoded)
    status, idx, measured = _decide(reader, entries, point, order, budget, certificate)
    if not memory.current():
        return finish("stale", decoded_pages=decoded)
    slot = entries[idx][0] if idx is not None else None
    return finish(
        status,
        measured=measured,
        decoded_pages=decoded,
        candidate=None if slot is None else slot.key,
        proof=None if slot is None else slot.proof,
        early=len(measured) < len(axes) and status != "deferred",
    )


def _exact(entries, rows, reader):
    cue = Field(tuple(sorted(rows)))
    scores = [distance(cue, f, reader.level_weight)[0] for _, f in entries]
    best = min(scores)
    if best > reader.max_score:
        return "distance_abstain", None
    if sum(s - best <= max(1e-8, reader.min_margin) for s in scores) > 1:
        return "ambiguous", None
    return "candidate_only", scores.index(best)


def _pairwise_gap(vectors, known, count, lower, upper, left, corners, best, margin):
    """Prove rank by subtracting distances before bounding shared unread axes.

    Restrict to equal effective masks: their coverage and divisors match.
    No reads of the pinned query occur in this function. Unequal masks retain
    the independent interval. The caller must separately certify the absolute
    upper threshold; an exact tie cannot be issued.
    """
    for rival in range(len(vectors)):
        if rival == best or lower[rival] > upper[best] + margin + _PAD:
            continue
        if not np.array_equal(known[rival], known[best]):
            return False
        unread = left & known[best]
        a, b = vectors[best, unread], vectors[rival, unread]
        # d(q,b)-d(q,a) = (b-a)·(b+a-2q), affine in q. Evaluate
        # six corners of the entire triangle x ordinal prism.
        diff = np.sum((b-a)[:, None, :] *
                      ((b+a)[:, None, :] - 2*corners[None, :, :]), axis=2)
        gap = lower[rival] - lower[best] + diff.min(axis=1).sum() / count[best]
        if not np.isfinite(gap) or gap <= margin + _PAD:
            return False
    return True


def _decide(reader, entries, point, order, budget, certificate="independent"):

    """Bound the final full-mask scores, including mask penalties from step 0."""
    axes = reader.sensor.axes
    positions = {i: j for j, (i, _) in enumerate(axes)}
    w = reader.level_weight
    margin = max(1e-8, reader.min_margin)

    # Triangle embedding and normalized ordinal in weighted Euclidean space.
    def embed(level, p):
        u, v = np.asarray(p) @ VERTICES
        return np.array([u, v, level / 63.0]) * scale

    scale = np.sqrt([(1 - w) / 3.0, (1 - w) / 3.0, w])
    vectors = np.zeros((len(entries), len(axes), 3))
    known = np.zeros(vectors.shape[:2], dtype=bool)
    for k, (_, f) in enumerate(entries):
        for i, l, p in f.rows:
            if i in positions:
                j = positions[i]
                vectors[k, j] = embed(l, p)
                known[k, j] = True
    count = known.sum(1)
    lower = 1.0 - count / len(axes)
    # Supremum over a simplex times a bounded ordinal occurs at a corner.
    # This also bounds the continuous interpolation of a single sensor.
    far = np.zeros_like(known, dtype=float)
    corners = np.array([embed(level, p) for p in np.eye(3) for level in (0, 63)])
    for corner in corners:
        np.maximum(far, np.sum((vectors - corner) ** 2, axis=2), out=far)
    far *= known / count[:, None]
    left = np.ones(len(axes), dtype=bool)
    measured = []
    rows = []
    while len(measured) < budget:
        j = int(np.argmax(left))
        if order in ("adaptive", "variance"):
            # Ignore a row only for selecting the next axis. Keep every
            # competing bound for the stopping rule and final ranking.
            upper = lower + far.sum(1)
            possible = lower <= upper.min() + margin + _PAD
            if order == "adaptive" and possible.sum() > 1:
                # A minimizer of partial cost and the closest other lower
                # bounds. Break numerical ties by canonical address order.
                lead = int(np.flatnonzero(lower <= lower.min() + _PAD)[0])
                rivals = possible.copy()
                rivals[lead] = False
                rivals &= lower <= lower[rivals].min() + margin + _PAD
                both = known[rivals] & known[lead]
                delta = vectors[rivals] - vectors[lead]
                gain = (np.sum(delta**2, axis=2) * both).mean(0)
            else:
                valid = known[possible]
                n = valid.sum(0)
                mean = vectors[possible].sum(0) / np.maximum(1, n)[:, None]
                spread = np.sum((vectors[possible] - mean) ** 2, axis=2)
                gain = (spread * valid).sum(0) / len(valid)
            # If possible rivals coincide, resolve the largest uncertainty.
            if gain[left].max() <= _PAD:
                gain = far[possible].max(0)
            j = int(np.flatnonzero(left & (gain >= gain[left].max() - _PAD))[0])
        row = reader.sensor.measure(point, j)
        measured.append(row[0])
        rows.append(row)
        left[j] = False
        if not left.any():
            status, idx = _exact(entries, rows, reader)
            return status, idx, tuple(measured)
        d = np.sum((vectors[:, j] - embed(*row[1:])) ** 2, axis=1)
        lower += d * known[:, j] / count
        far[:, j] = 0
        if order == "full":
            continue
        if lower.min() > reader.max_score + _PAD:
            return "distance_abstain", None, tuple(measured)
        upper = lower + far.sum(1)
        best = int(upper.argmin())
        if upper[best] + _PAD <= reader.max_score and np.all(
            (np.arange(len(entries)) == best) | (lower > upper[best] + margin + _PAD)
        ):
            return "candidate_only", best, tuple(measured)
        # Extra work only at the budget boundary, where the independent
        # certificate would otherwise defer. No policy relaxation.
        if (certificate == "pairwise" and len(measured) == budget
                and upper[best] + _PAD <= reader.max_score
                and _pairwise_gap(vectors, known, count, lower, upper, left,
                                  corners, best, margin)):
            return "candidate_only", best, tuple(measured)
    return "deferred", None, tuple(measured)
