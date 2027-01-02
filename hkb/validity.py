"""Empirical support for a versioned prediction, including interior holes."""
from dataclasses import dataclass
import numpy as np
from .core import _names, digest
from .panels import Origin
from .witness import Source, Unresolved


def matrix(x, width):
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or not a.size or a.shape[1] != width or not np.isfinite(a).all():
        raise ValueError("finite input rows of the declared arity required")
    return a


def distance(x, z):
    return np.sqrt(np.sum((x[:, None, :]-z[None, :, :])**2, axis=2))


@dataclass(frozen=True)
class Sample:
    source: Source
    inputs: tuple
    outputs: tuple
    units: tuple
    mode: str

    def __post_init__(self):
        if (type(self.inputs) is not tuple or type(self.units) is not tuple or not self.units
                or type(self.outputs) is not tuple or not isinstance(self.source, Source)
                or any(type(a) is not tuple for a in self.inputs)):
            raise ValueError("immutable source, readings and units required")
        _names(self.mode, *self.units)
        matrix(self.inputs, len(self.units))
        if (np.shape(self.outputs) != (len(self.inputs),) or
                not np.isfinite(self.outputs).all()):
            raise ValueError("invalid observations")

    @classmethod
    def read(cls, source, x, y, units=("1", "1"), mode="lab"):
        x = matrix(x, len(units))
        y = np.asarray(y, dtype=float)
        if not isinstance(source, Source) or y.shape != (len(x),) or not np.isfinite(y).all():
            raise ValueError("invalid observations")
        _names(mode, *units)
        return cls(source, tuple(map(tuple, x.tolist())), tuple(y.tolist()), tuple(units), mode)

    @property
    def origin(self):
        # Same intervention, even under a different label, cannot be a new witness.
        ids = frozenset(digest([self.mode, self.units, [x+0. for x in row]]) for row in self.inputs)
        return Origin(self.source.groups, ids, frozenset([digest([self.inputs, self.outputs])]))

    def independent(self, other):
        if self.units != other.units or self.mode != other.mode:
            raise ValueError("different experiment or units")
        return self.origin.separate(other.origin)


@dataclass(frozen=True)
class Coverage:
    accepted: np.ndarray
    nearest: np.ndarray
    density: np.ndarray
    local_rms: np.ndarray


@dataclass(frozen=True)
class Chart:
    law: str
    units: tuple
    mode: str
    points: tuple
    errors: tuple
    scale: tuple
    radius: float
    tolerance: float
    origin: Origin

    @classmethod
    def fit(cls, law, blocks, predict, tolerance):
        _names(law)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid error limit")
        first, *rest = blocks
        origin = first.origin
        for b in rest:
            if b.units != first.units or b.mode != first.mode:
                raise ValueError("incompatible measurement context")
            origin = origin.separate(b.origin)
        x = np.concatenate([b.inputs for b in (first, *rest)])
        y = np.concatenate([b.outputs for b in (first, *rest)])
        response = np.asarray(predict(x), float)
        if response.shape != y.shape or not np.isfinite(response).all():
            raise ValueError("malformed predictions")
        err = y-response
        # Identical instrument settings must not artificially increase local density.
        points, ix = np.unique(x, axis=0, return_inverse=True)
        if len(points) < 6:
            raise ValueError("insufficient distinct support")
        worst = np.zeros(len(points))
        for i, e in zip(ix.ravel(), err):
            if abs(e) >= abs(worst[i]):
                worst[i] = e
        scale = np.ptp(points, axis=0)
        safe = np.where(scale > 0, scale, 1.)
        d = distance(points/safe, points/safe)
        # Third distinct neighbour, excluding the row itself.
        radius = min(.20, 1.65*float(np.quantile(np.partition(d, 3)[:, 3], .95)))
        return cls(law, first.units, first.mode, tuple(map(tuple, points.tolist())),
                   tuple(worst.tolist()), tuple(scale.tolist()), radius, tolerance, origin)

    @property
    def counterexamples(self):
        return tuple((p, e) for p, e in zip(self.points, self.errors) if abs(e) > self.tolerance)

    @property
    def key(self):
        return digest([self.law, self.mode, self.units, self.points, self.errors,
                       self.radius, self.tolerance, sorted(self.origin.groups), sorted(self.origin.facts)])

    def inspect(self, x, *, units, mode, withdrawn=()):
        if self.origin.groups.intersection(withdrawn):
            raise Unresolved("withdrawn_support")
        if tuple(units) != self.units or mode != self.mode:
            raise Unresolved("different_units_or_observer")
        x = matrix(x, len(self.units))
        p, span = np.asarray(self.points), np.asarray(self.scale)
        constant = (span == 0)
        valid = np.all(x[:, constant] == p[0, constant], axis=1)
        scale = np.where(constant, 1., span)
        d = distance(x/scale, p/scale)
        ix = np.argsort(d, axis=1, kind="stable")[:, :4]
        e = np.asarray(self.errors)[ix]
        rms = np.sqrt(np.mean(e**2, axis=1))
        density = (d <= self.radius).sum(axis=1)
        nearest = np.min(d, axis=1)
        inside = ((density >= 3) & (rms <= self.tolerance) & valid
                  & (abs(e[:, 0]) <= self.tolerance))
        return Coverage(inside, nearest, density, rms)


@dataclass(frozen=True)
class Restriction:
    """Pull a parent's domain back along a measured argument transformation."""
    chart: Chart
    units: tuple
    transform: object

    def accepts(self, x, mode, withdrawn=()):
        return self.chart.inspect(self.transform(x), units=self.units, mode=mode,
                                  withdrawn=withdrawn).accepted


def intersection(x, restrictions, *, mode, withdrawn=()):
    if not restrictions:
        raise ValueError("missing parent evidence")
    return np.logical_and.reduce([r.accepts(x, mode, withdrawn) for r in restrictions])
