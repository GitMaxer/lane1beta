"""Induce common response operators from independent, audited exception laws."""
from dataclasses import dataclass, replace
import numpy as np
from .core import digest
from .measurement import _dimension
from .offspring import Family, design
from .panels import Origin
from .witness import Unresolved

# (power of distance, link exponent). Zero distance power selects Cartesian
# second-order features. Exponent zero is the log limit of the power link.
GRAMMAR = tuple((0., p) for p in (-1., -.5, 0., .25, .5, .75, 1., 1.5, 2.)) + (
    (.5, 1.), (1., 1.), (1.5, 1.), (2., 1.))


def _features(x, radial):
    if not radial:
        return design(x)
    r = np.linalg.norm(x, axis=1)**radial
    return np.column_stack((np.ones(len(r)), r, r*r))


def _invert(z, power):
    if power == 0:
        return np.exp(np.clip(z, -60., 30.))
    if power < 0:
        # Nonpositive inverse bases must be rejected by the amplitude guard.
        return np.maximum(z, 1e-10)**(1/power)
    return np.maximum(z, 0.)**(1/power)


@dataclass(frozen=True)
class Profile:
    operation: tuple
    center: tuple
    scale: tuple
    coefficients: tuple
    amplitude: float
    definition: str = ""

    def __post_init__(self):
        if (self.operation not in GRAMMAR or len(self.center) != 2 or len(self.scale) != 2
                or min(self.scale) <= 0 or self.amplitude == 0
                or len(self.coefficients) != (3 if self.operation[0] else 6)
                or not np.isfinite((*self.center, *self.scale, *self.coefficients,
                                    self.amplitude)).all()):
            raise ValueError("invalid normalized response")

    @property
    def cap_sign(self):
        return 1 if self.amplitude > 0 else -1

    @property
    def limit(self):
        return 2*abs(self.amplitude)

    def predict(self, x):
        radial, power = self.operation
        z = _features((x-self.center)/self.scale, radial) @ self.coefficients
        return self.amplitude*_invert(z, power)


def _coordinates(x, y):
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    if min(scale) <= 1e-10 or not (np.all(y > 0) or np.all(y < 0)):
        return None
    return center, scale, float(y[np.argmax(abs(y))])


def _solve(table, target):
    coef, _, rank, _ = np.linalg.lstsq(table, target, rcond=1e-8)
    return coef if rank == table.shape[1] else None


def _radial_center(x, y, power):
    """Refine the center of the annulus. Never use a held-out reading."""
    circle = np.column_stack((2*x, np.ones(len(x))))
    start = _solve(circle, (x*x).sum(axis=1))
    if start is None:
        return None
    best, center = np.inf, start[:2]
    grid = np.indices((3, 3)).reshape(2, -1).T-1
    for step in (.08, .04, .02, .01, .005, .0025, .00125):
        for c in center+step*grid:
            table = _features(x-c, power)
            coef = _solve(table, y)
            if coef is None or coef[2] >= 0:
                continue
            err = np.mean((table@coef-y)**2)
            if err < best:
                best, center = err, c
    return center if np.isfinite(best) else None


def _fit(x, y, op, definition):
    center, scale, amplitude = _coordinates(x, y)
    radial, p = op
    u = y/amplitude
    if radial:
        scale = np.full(2, np.mean(scale))
        offset = _radial_center((x-center)/scale, u, radial)
        if offset is None:
            return None
        center = center+scale*offset
    table = _features((x-center)/scale, radial)
    target = np.log(u) if p == 0 else u**p
    coef = _solve(table, target)
    if coef is None:
        return None
    if not radial:
        a, b, c = coef[3:]
        if (a >= 0 if p >= 0 else a <= 0) or 4*a*c <= b*b:
            return None
    return Profile(op, tuple(center.tolist()), tuple(scale.tolist()),
                   tuple(coef.tolist()), amplitude, definition)


def _context(family):
    sample = family.archive.opening.sample
    if len(sample.units) != 2:
        raise ValueError("two named coordinate roles required")
    dims = tuple(_dimension(u) for u in sample.units)
    return sample.mode, sample.units, dims


def _groups(family):
    data = family.archive.opening.sample
    x = np.asarray(data.inputs)
    y = data.outputs-family.archive.parent.model.predict(x)
    for indices in family.groups:
        yield x[list(indices)], y[list(indices)]


@dataclass(frozen=True)
class Definition:
    operation: tuple
    witnesses: tuple
    context: tuple

    @property
    def key(self):
        return digest(["shared.14", self.operation, self.witnesses, self.context])


@dataclass(frozen=True)
class Vocabulary:
    """Retain the complete decisions, including counterexamples to pooling."""
    context: tuple
    definitions: tuple
    pooled: tuple
    trials: tuple
    origin: Origin

    @property
    def key(self):
        return digest([self.context, [d.key for d in self.definitions], self.pooled,
                       [(r.family.key, r.witnesses) for r in self.trials]])

    def direct_dependencies(self, group):
        return tuple(d.key for d in self.definitions
                     if any(group in c.sources and c.key in d.witnesses
                            for r in self.trials for c in r.children))


def generalize(trials):
    """One vote per independent environment, never per row of one experiment."""
    trials = tuple(trials)
    if len(trials) < 2:
        raise ValueError("at least two environments required")
    context = _context(trials[0].family)
    origin = Origin(frozenset(), frozenset(), frozenset())
    votes, features, outputs = {}, [], []
    for decision in trials:
        if _context(decision.family) != context or decision.probes:
            raise ValueError("incompatible definition source")
        origin = origin.separate(decision.origin)
        groups = list(_groups(decision.family))
        seen = set()
        for child in decision.children:
            x, y = groups[child.group]
            coords = _coordinates(x, y)
            if coords is None:
                continue
            center, scale, amplitude = coords
            features.append(design((x-center)/scale))
            outputs.append(y/amplitude)
            term = child.operator
            if isinstance(term, Profile) and term.operation not in seen:
                votes.setdefault(term.operation, []).append(child.key)
                seen.add(term.operation)
    if not features:
        raise Unresolved("no_supported_children")
    coef = _solve(np.vstack(features), np.concatenate(outputs))
    if coef is None:
        raise Unresolved("unidentified_pool")
    definitions = tuple(Definition(op, tuple(sorted(keys)), context)
                        for op, keys in sorted(votes.items()) if len(keys) >= 2)
    return Vocabulary(context, definitions, tuple(coef.tolist()), trials, origin)


@dataclass(frozen=True)
class Derived(Family):
    vocabulary: Vocabulary | None
    method: str
    proposals: tuple

    def __post_init__(self):
        super().__post_init__()
        parent = self.vocabulary.key if self.vocabulary else None
        object.__setattr__(self, "key", digest([self.key, parent, self.method, self.proposals]))

    def audit(self, first, second):
        result = super().audit(first, second)
        if not self.vocabulary:
            return result
        # The selection of the dictionary also used negative decisions.
        # Conservatively track all of them, including the pooled comparison.
        combined = result.origin.separate(self.vocabulary.origin)
        return replace(result, origin=combined, witnesses=result.witnesses+(self.vocabulary.key,))


def evolve_family(family, *, method="free", vocabulary=None, withdrawn=()):
    """Transfer shape, re-estimate local roles. No audit or final outcome is read."""
    if method not in ("free", "shared", "pooled", "adaptive") or (method == "free") != (vocabulary is None):
        raise ValueError("supply a vocabulary precisely for shared and pooled models")
    context = _context(family)
    dims = context[-1]
    if family.archive.origin.groups.intersection(withdrawn):
        raise Unresolved("withdrawn_parent")
    if vocabulary:
        if vocabulary.context != context:
            raise ValueError("incompatible roles, dimensions or source mode")
        if vocabulary.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_definition")
        vocabulary.origin.separate(family.archive.origin)
    ops = ({d.operation: d.key for d in vocabulary.definitions} if vocabulary else
           dict.fromkeys(GRAMMAR, ""))
    t = family.archive.parent.chart.tolerance
    models, ledger = [], []
    for (x, y), old in zip(_groups(family), family.models):
        if len(y) < 12 or _coordinates(x, y) is None:
            models.append(None if method == "pooled" else old)
            ledger.append(())
            continue
        if method == "pooled":
            c, s, a = _coordinates(x, y)
            models.append(Profile((0., 1.), tuple(c.tolist()), tuple(s.tolist()),
                                  vocabulary.pooled, a, vocabulary.key))
            ledger.append(())
            continue
        # Preserve simple supported explanations and two overlapping caps.
        winner = old
        best = float(np.sqrt(np.mean((old.predict(x)-y)**2))) if old else np.inf
        scores = []
        if best > .25*t:
            stages = [ops]
            if method == "adaptive":
                stages.append({op: "" for op in GRAMMAR if op not in ops})
            for stage in stages:
                if best <= .25*t:
                    break
                for op, key in stage.items():
                    if op[0] and dims[0] != dims[1]:
                        continue
                    m = _fit(x, y, op, key)
                    error = float(np.sqrt(np.mean((m.predict(x)-y)**2))) if m else None
                    scores.append((op, error))
                    if error is not None and error < best:
                        winner, best = m, error
        models.append(winner)
        ledger.append(tuple(scores))
    return Derived(family.archive, family.mode, family.groups, tuple(models),
                   family.scale, family.radius, vocabulary, method, tuple(ledger))
