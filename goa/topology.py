"""Identify wrapped coordinates under an explicit per-sample motion bound."""
from dataclasses import dataclass
from math import isfinite, remainder
import numpy as np
from hkb.core import digest, _names
from hkb.panels import Origin
from hkb.witness import Source, Unresolved


@dataclass(frozen=True)
class Track:
    source: Source
    run: str
    points: tuple

    def read(self):
        _names(self.run)
        x = np.asarray(self.points, float)
        if x.ndim != 2 or len(x) < 10 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("finite trajectory required")
        return x, Origin(self.source.groups, frozenset([self.run]),
                         frozenset([digest(x.tolist())]))


def _period(x, step):
    delta = np.diff(x)
    seams = np.flatnonzero(abs(delta) > step)
    if not len(seams):
        return None
    samples = []
    for i in seams:
        # Use the surrounding local velocity, without disclosing any true angles.
        if 0 < i < len(delta)-1 and max(abs(delta[i-1]), abs(delta[i+1])) <= step:
            samples.append(abs(delta[i] - (delta[i-1]+delta[i+1])/2))
    if len(samples) < 3:
        raise Unresolved("insufficient repeated seam evidence")
    p = float(np.median(samples))
    if p <= 2*step or np.ptp(x) > p + .1*step or np.ptp(samples) > .5*step:
        raise Unresolved("inconsistent seams")
    return p


def _lift(x, periods, step):
    d = np.diff(x, axis=0)
    for i, p in enumerate(periods):
        if p:
            if np.ptp(x[:, i]) > p + .1*step or np.sum(abs(d[:, i]) > step) < 2:
                raise Unresolved("seam did not replicate")
            d[:, i] -= p*np.rint(d[:, i]/p)
    if np.max(abs(d)) > step:
        raise Unresolved("motion bound violated")
    return d


@dataclass(frozen=True)
class Topology:
    periods: tuple
    dimension: int
    step: float
    origin: Origin
    key: str

    @property
    def geometry(self):
        cyclic = sum(p is not None for p in self.periods)
        if not cyclic:
            return "locally-linear"
        if cyclic > self.dimension:
            return "coupled"
        if cyclic < len(self.periods):
            return "mixed"
        return "circle" if cyclic == 1 else "torus"


def discover(opening, check, *, step, relative_noise=.02):
    """Report only local linear support without a seam. No global proof from an arc."""
    if not isfinite(step) or step <= 0 or not 0 < relative_noise < 1:
        raise ValueError("positive bound and relative threshold required")
    x, a = opening.read()
    y, b = check.read()
    origin = a.separate(b)
    if x.shape[1] != y.shape[1]:
        raise ValueError("incompatible trajectories")
    periods = tuple(_period(col, step) for col in x.T)

    def dimension(track):
        motion = _lift(track, periods, step)
        s = np.linalg.svd(motion, compute_uv=False)
        if s[0] <= 1e-10:
            raise Unresolved("no identifiable motion")
        return int(np.sum(s > s[0]*relative_noise))

    rank = dimension(x)
    if rank != dimension(y):
        raise Unresolved("unstable dimension")
    key = digest([periods, rank, step, relative_noise, sorted(origin.facts),
                  sorted(origin.groups), opening.run, check.run])
    return Topology(periods, rank, step, origin, key)


def displacement(values, mode, period=None, step=None):
    """Signed orientation uses endpoints. Accumulation needs a unique lift."""
    if (len(values) < 2 or values[0] is None or values[-1] is None or
            not all(isfinite(x) for x in values if x is not None)):
        raise ValueError("finite endpoints required")
    raw = values[-1]-values[0]
    if mode == "raw":
        return raw
    if mode not in ("phase", "lift") or not period or not isfinite(period) or period <= 0:
        raise ValueError("wrapped operator requires period")
    if mode == "phase":
        delta = remainder(raw, period)
        if abs(delta) == period/2:
            raise Unresolved("ambiguous half turn")
        return delta
    if step is None or not isfinite(step) or not 0 < step < period/2:
        raise Unresolved("ambiguous sampling interval")
    total, last = 0., 0
    for i in range(1, len(values)):
        if values[i] is None:
            continue
        limit = (i-last)*step
        d = remainder(values[i]-values[last], period)
        if limit >= period/2 or abs(d) > limit:
            raise Unresolved("unknown winding")
        total += d
        last = i
    return total
