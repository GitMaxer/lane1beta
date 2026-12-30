"""Paired interventions on a fixed environment input, independent of donor and search data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .discovery import frozen
from .geometry import unit
from .laws import MAX_STEPS, MAX_TRIALS, LawHierarchy, Path, _signature
from .operators import Prediction
from .schema import _ref

MAX_ERROR = 0.025
MIN_FACTS = 8
MIN_PAIRS = 8
MAX_GAP = 0.05


@dataclass(frozen=True)
class Change:
    kind: str
    step: int

    def __post_init__(self):
        if (
            type(self.kind) is not str
            or self.kind not in ("omit", "swap")
            or type(self.step) is not int
            or not 0 <= self.step < MAX_STEPS
        ):
            raise ValueError("one valid intervention required")

    def rewrite(self, path):
        i = self.step
        if i >= len(path) or self.kind == "swap" and i + 1 >= len(path):
            raise ValueError("intervention outside program")
        if self.kind == "omit":
            return path[:i] + path[i + 1 :]
        return path[:i] + (path[i + 1], path[i]) + path[i + 2 :]


@dataclass(frozen=True, eq=False)
class Trial:
    """One external source group. Branches share the same initial conditions."""

    group: str
    before: np.ndarray
    after: np.ndarray
    branches: tuple[tuple[Change, np.ndarray], ...] = ()

    def __post_init__(self):
        _ref(self.group)
        if type(self.branches) is not tuple or len(self.branches) > 2 * MAX_STEPS - 1:
            raise ValueError("bounded branch tuple required")
        seen = set()
        clean = []
        for row in self.branches:
            if (
                type(row) is not tuple
                or len(row) != 2
                or type(row[0]) is not Change
                or row[0] in seen
            ):
                raise ValueError("distinct interventions required")
            seen.add(row[0])
            clean.append((row[0], unit(row[1])))
        object.__setattr__(self, "before", unit(self.before))
        object.__setattr__(self, "after", unit(self.after))
        object.__setattr__(self, "branches", tuple(clean))


def _validate(lab, facts, probes=(), *, discovery=()):
    groups, signals = map(set, lab._graph._law_sources)
    for batch, paired in ((facts, False), (probes, True), (discovery, None)):
        if type(batch) is not tuple or len(batch) > MAX_TRIALS:
            raise ValueError("bounded trial tuples required")
        for t in batch:
            if type(t) is not Trial or t.group in groups:
                raise ValueError("duplicate or invalid source")
            if paired and not t.branches:
                raise ValueError("paired probes require an intervention")
            if paired is False and t.branches:
                raise ValueError("keep endpoint search blind to interventions")
            keys = {
                _signature(x) for x in (t.before, t.after, *(v for _, v in t.branches))
            }
            if signals & keys:
                raise ValueError("replayed physical observation")
            groups.add(t.group)
            signals.update(keys)
            for change, _ in t.branches:
                change.rewrite(tuple(range(lab.steps)))


@dataclass(frozen=True)
class Candidate:
    path: Path
    mse: float
    space: int


@dataclass(frozen=True)
class Search:
    status: str
    candidates: tuple[Candidate, ...] = ()
    suggested: Change | None = None

    @property
    def execution_permitted(self):
        return False


@dataclass(frozen=True)
class Review:
    path: Path
    status: str
    mse: float | None = None
    worst_ratio: float | None = None


def _basis(rows):
    # Discard directions supported only by numerical noise.
    _, singular, vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    return frozen(vt[singular >= 0.01 * singular[0]])


def _gap(basis, x):
    return np.linalg.norm(x - (x @ basis.T) @ basis)


@dataclass(frozen=True, eq=False)
class _Coverage:
    inputs: tuple
    positions: tuple

    @classmethod
    def from_probes(cls, lab, path, facts, probes):
        # Track positions, not just tokens: repeated operators may have different domains.
        positions = tuple(range(len(path)))
        incoming = [[] for _ in positions]
        inputs = {None: [t.before for t in probes]}
        for t in probes:
            for change, _ in t.branches:
                inputs.setdefault(change, []).append(t.before)
        for change, rows in inputs.items():
            order = positions if change is None else change.rewrite(positions)
            for x in rows:
                v = x
                for i in order:
                    incoming[i].append(v)
                    v = lab._apply((path[i],), v)
        domains = (_basis([t.before for t in facts]), *map(_basis, inputs.values()))
        return cls(domains, tuple(map(_basis, incoming)))

    def apply(self, lab, path, change, x):
        v = unit(x)
        if any(_gap(b, v) > MAX_GAP for b in self.inputs):
            return None
        order = tuple(range(len(path)))
        if change is not None:
            order = change.rewrite(order)
        for i in order:
            if _gap(self.positions[i], v) > MAX_GAP:
                return None
            v = lab._apply((path[i],), v)
            if v is None:
                return None
        return v


@dataclass(frozen=True)
class Verdict:
    status: str
    reviews: tuple[Review, ...] = ()
    path: Path = ()
    _lab: LawHierarchy | None = field(default=None, repr=False, compare=False)
    _coverage: _Coverage | None = field(default=None, repr=False, compare=False)

    _evidence: tuple = field(default=(), repr=False, compare=False)

    def contexts(self):
        """Start an immutable revision history for a verified composition."""
        from .law_evolution import ContextLaw

        return ContextLaw.from_verdict(self)

    @property
    def execution_permitted(self):
        return False

    def suggest_inputs(self, pool, limit=8):
        """Rank unlabelled directions for a fresh experiment. Return pool indices only."""
        if (
            type(pool) is not tuple
            or len(pool) > MAX_TRIALS
            or type(limit) is not int
            or not 1 <= limit <= MAX_TRIALS
        ):
            raise ValueError("bounded input pool and positive limit required")
        if (
            self.status != "verified"
            or self._coverage is None
            or self._lab is None
            or not self._lab.current
        ):
            return ()
        scores = []
        seen = set()
        for i, x in enumerate(pool):
            v = unit(x)
            key = _signature(v)
            if key in seen or self._lab._apply(self.path, v) is None:
                continue
            seen.add(key)
            gap = max(_gap(b, v) for b in self._coverage.inputs)
            if gap > MAX_GAP:
                scores.append((-gap, i))
        return tuple(i for _, i in sorted(scores)[:limit])

    def predict(self, x, change=None):
        if self.status != "verified" or self._lab is None or self._coverage is None:
            return Prediction(self.status)
        if not self._lab.current:
            return Prediction("stale")
        if change is not None and type(change) is not Change:
            raise ValueError("Change required")
        path = self.path if change is None else change.rewrite(self.path)
        v = self._coverage.apply(self._lab, self.path, change, x)
        if v is None:
            return Prediction("outside_domain")
        return Prediction("forecast", v, path)


def _screen(lab, facts):
    if lab.status != "ready":
        return Search(lab.status)
    if len(facts) < MIN_FACTS:
        return Search("insufficient_facts")
    x = np.stack([r.before for r in facts])
    y = np.stack([r.after for r in facts])
    choices = []
    for i, space in enumerate(lab.top.spaces):
        if len(space.members) > 1 and space.lower_bound(x, y) > MAX_ERROR + 1e-10:
            continue
        for p in space.members:
            z = x @ p.matrix
            size = np.linalg.norm(z, axis=1, keepdims=True)
            if np.min(size) < 1e-10:
                continue
            error = float(np.mean(np.sum((z / size - y) ** 2, axis=1)))
            if error <= MAX_ERROR and all(lab._apply(p.path, v) is not None for v in x):
                choices.append(Candidate(p.path, error, i))
    if not choices:
        return Search("no_fit")
    choices.sort(key=lambda c: (c.mse, c.path))
    return Search("proposed", tuple(choices), _suggest(lab, choices, x))


def _suggest(lab, choices, x, seen=()):
    """Ask first for the omission with greatest disagreement on the search inputs."""
    best = None
    for i in range(lab.steps):
        change = Change("omit", i)
        if change in seen:
            continue
        predictions = []
        for candidate in choices:
            path = change.rewrite(candidate.path)
            values = [lab._apply(path, v) for v in x]
            if any(v is None for v in values):
                break
            predictions.append(values)
        else:
            if len(choices) > 1:
                score = float(np.var(predictions, axis=0).sum())
            else:
                full = np.stack([lab._apply(choices[0].path, v) for v in x])
                score = float(np.sum((full - predictions[0]) ** 2))
            if best is None or score > best[0]:
                best = score, change
    return best[1] if best else None


def screen(lab, facts):
    _validate(lab, facts)
    return _screen(lab, facts)


def _review(lab, path, probes):
    residuals = []
    effects = {}
    for t in probes:
        v = lab._apply(path, t.before)
        if v is None:
            return Review(path, "outside_domain")
        residuals.append(float(np.sum((v - t.after) ** 2)))
        for change, observed in t.branches:
            alternate = lab._apply(change.rewrite(path), t.before)
            if alternate is None:
                return Review(path, "outside_domain")
            actual = observed - t.after
            delta = (alternate - v) - actual
            effects.setdefault(change, []).append(
                (float(actual @ actual), float(delta @ delta), residuals[-1])
            )
    mse = float(np.mean(residuals))
    if mse > MAX_ERROR:
        return Review(path, "endpoint_mismatch", mse)
    worst = 0.0
    for values in effects.values():
        reference, error, factual = np.mean(values, axis=0)
        if factual > MAX_ERROR:
            return Review(path, "endpoint_mismatch", mse)
        if reference < 0.03:
            return Review(path, "inactive_intervention", mse)
        worst = max(worst, float(error / reference))
        if error > MAX_ERROR or error > 0.10 * reference:
            return Review(path, "effect_mismatch", mse, worst)
    return Review(path, "supported", mse, worst)


def _counts(probes):
    counts = {}
    for t in probes:
        for change, _ in t.branches:
            counts[change] = counts.get(change, 0) + 1
    return counts


def narrow(lab, facts, probes):
    _validate(lab, facts, probes)
    result = _screen(lab, facts)
    if not result.candidates or not probes:
        return result
    counts = _counts(probes)
    if not counts or any(n < MIN_PAIRS for n in counts.values()):
        return Search("insufficient_interventions")
    remaining = tuple(
        c
        for c in result.candidates
        if _review(lab, c.path, probes).status == "supported"
    )
    if not remaining:
        return Search("refuted")
    x = np.stack([r.before for r in facts])
    return Search("proposed", remaining, _suggest(lab, remaining, x, counts))


def verify(lab, facts, probes):
    _validate(lab, facts, probes)
    result = _screen(lab, facts)
    if not result.candidates:
        return Verdict(result.status)
    counts = _counts(probes)
    if any(
        counts.get(Change("omit", i), 0) < MIN_PAIRS for i in range(lab.steps)
    ) or any(n < MIN_PAIRS for n in counts.values()):
        return Verdict("insufficient_interventions")
    trials = tuple(_review(lab, c.path, probes) for c in result.candidates)
    active = [r.path for r in trials if r.status == "supported"]
    if len(active) != 1:
        return Verdict("ambiguous" if active else "refuted", trials)
    coverage = _Coverage.from_probes(lab, active[0], facts, probes)
    return Verdict("verified", trials, active[0], lab, coverage, (facts, probes))
