"""Frozen physical hypotheses for an existing U07 residual coordinate."""
from dataclasses import dataclass, replace
import numpy as np
from .core import digest
from .latent import Coordinate, infer_coordinate
from .measurement import Expansion, Product


@dataclass(frozen=True)
class Anchor:
    role: str
    unit: str
    nominal: str
    scale: float
    power: int
    offset: float
    gain: float
    score: float
    bounds: tuple

    def project(self, x):
        """SI setting -> latent coordinate. No head measurements needed."""
        return self.offset + self.gain*(np.asarray(x)/self.scale)**self.power

    def invert(self, z):
        """Inverse on the positive branch, leaving impossible values missing."""
        ratio = (np.asarray(z)-self.offset)/self.gain
        return self.scale*np.where(ratio > 0, ratio, np.nan)**self.power

    def operator(self, coord):
        base = coord.laws[0].operator
        axis = Product(coord.slope*self.gain, "1",
                       ((self.role, self.unit, self.power),
                        (self.nominal, self.unit, -self.power)))
        return Expansion(base, 1 + coord.intercept + coord.slope*self.offset, (axis,))


def _fit(x, y):
    design = np.column_stack((np.ones(len(x)), x))
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-10)
    if rank != 2 or not np.isfinite(coef).all():
        raise ValueError("unidentifiable calibration")
    return coef


def _anchors(train, z, controls):
    target = train.laws[0]
    blocked = {law.head for law in train.laws}
    for law in train.laws:
        blocked.update(law.operator.inputs)
        blocked.update(k for k, _ in law.conditions)
    columns = train.target.columns
    variance = np.sum((z-z.mean())**2)
    for role in sorted(controls):
        keys = [k for k in columns if k[0] == role]
        if role in blocked or len(keys) != 1:
            raise ValueError("need a distinct, measured, non-premise control")
        _, unit = keys[0]
        refs = [k for k, u in target.operator.arguments if u == unit]
        if len(refs) != 1 or unit == "1":
            raise ValueError("need a unique dimensional reference")
        nominal, = refs
        scale, *other = columns[nominal, unit]
        x = np.asarray(columns[role, unit])
        if not all(v == scale for v in other) or len(np.unique(x)) < 3:
            raise ValueError("need a constant nominal and at least three settings")
        fits = []
        for power in (1, -1):
            t = (x/scale)**power
            offset, gain = _fit(t, z)
            score = 1 - np.sum((z-offset-gain*t)**2)/variance
            bounds = (float(min(x)), float(max(x)))
            fits.append(Anchor(role, unit, nominal, scale, power, float(offset),
                               float(gain), float(score), bounds))
        yield max(fits, key=lambda a: a.score)


@dataclass(frozen=True)
class Study:
    coordinate: Coordinate
    anchors: tuple
    offsets: tuple
    gains: tuple
    premises: tuple
    support: tuple

    @property
    def key(self):
        return digest([self.coordinate.key, [vars(a) for a in self.anchors],
                       self.offsets, self.gains, self.premises, self.support])

    @property
    def contenders(self):
        return tuple(a for a in self.anchors if a.score >= .90)

    def responses(self, z):
        return self.offsets + np.outer(z, self.gains)

    def _revision(self, anchor, bounds, key, origin):
        """Restrict the new reading to the tested nominal and setting range."""
        base = self.coordinate.laws[0]
        # Observed support already lies inside the parent law's domain.
        domain = self.support + ((anchor.role, *bounds),)
        return replace(base, operator=anchor.operator(self.coordinate), domain=domain,
                       version=key, parent=base.key, sources=tuple(sorted(origin.groups)))


def ground(train, controls):
    """Fit z without controls, then rank the supplied manipulable roles by R²."""
    controls = tuple(controls)
    if not controls or len(set(controls)) != len(controls):
        raise ValueError("need unique controls")
    coord = infer_coordinate(train)
    if coord.status != "proposed" or train.settings_linked:
        raise ValueError("need an independently observed shared coordinate")
    if not isinstance(train.laws[0].operator, Product):
        raise ValueError("need a product baseline")
    z = coord.project(train)
    # Resolve numerical ties deterministically, without looking at interventions.
    axes = tuple(sorted(_anchors(train, z, controls), key=lambda a: (-round(a.score, 12), a.role)))
    offsets, gains = _fit(z, np.asarray(train.x)-1)
    premises = tuple(sorted({k for law in train.laws for k in law.operator.arguments}))
    settings = set(premises) | {(a.role, a.unit) for a in axes}
    for point in train.target.points:
        if any(u != 0 for k, unit, *_, u in point.inputs if (k, unit) in settings):
            raise ValueError("this protocol requires exact settings")
    support = tuple((k, min(train.target.columns[k, unit]), max(train.target.columns[k, unit]))
                    for k, unit in train.laws[0].operator.arguments)
    return Study(coord, axes, (coord.intercept, *offsets.tolist()),
                 (coord.slope, *gains.tolist()), premises, support)
