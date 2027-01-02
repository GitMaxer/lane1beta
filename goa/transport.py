"""Local linear charts across two views. Refuse ambiguous or extrapolated transport."""
from dataclasses import dataclass
import numpy as np
from hkb.core import digest, _names
from hkb.geometry import LocalFrame
from hkb.panels import Origin
from hkb.witness import Unresolved


@dataclass(frozen=True)
class Anchors:
    """Common verified entity IDs, two coordinate matrices, upstream sources."""
    ids: tuple
    x: tuple
    y: tuple
    groups: tuple

    def matrices(self):
        if not self.groups or not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError("unique shared anchors and sources required")
        _names(*self.ids, *self.groups)
        x, y = np.asarray(self.x, float), np.asarray(self.y, float)
        if any(a.ndim != 2 or not a.shape[1] or len(a) != len(self.ids)
               or not np.isfinite(a).all() for a in (x, y)):
            raise ValueError("invalid anchor matrices")
        origin = Origin(frozenset(self.groups), frozenset(self.ids),
                        frozenset(digest([a, b]) for a, b in zip(self.x, self.y)))
        return x, y, origin


@dataclass(frozen=True)
class Bridge:
    versions: tuple
    origin: Origin
    pin: str
    x0: tuple
    y0: tuple
    q: tuple
    mapping: tuple
    radius: float
    error: float
    tolerance: float

    @classmethod
    def fit(cls, versions, training, audit, *, tolerance=1e-6):
        if not np.isfinite(tolerance) or tolerance <= 0 or len(versions) != 2:
            raise ValueError("pin two coordinate versions and a tolerance")
        _names(*versions)
        x, y, a = training.matrices()
        u, v, b = audit.matrices()
        origin = a.separate(b)
        if len(u) < 3 or x.shape[1] != u.shape[1] or y.shape[1] != v.shape[1]:
            raise ValueError("independent aligned audit required")
        x0, y0 = x.mean(axis=0), y.mean(axis=0)
        q = LocalFrame.around(x - x0).q
        z = (x - x0) @ q
        if len(x) < z.shape[1]+2:
            raise Unresolved("underdetermined")
        mapping = np.linalg.lstsq(z, y-y0, rcond=1e-10)[0]
        if np.linalg.matrix_rank(mapping) < z.shape[1]:
            raise Unresolved("irreversible")
        radius = float(np.linalg.norm(z, axis=1).max())
        worst = 0.
        for left, right in ((x, y), (u, v)):
            code = (left-x0) @ q
            forward = y0 + code @ mapping
            reverse = x0 + (right-y0) @ np.linalg.pinv(mapping) @ q.T
            worst = max(worst, *(float(np.linalg.norm(d, axis=1).max())
                                  for d in (forward-right, reverse-left)))
        if not np.isfinite(worst) or worst > tolerance:
            raise Unresolved("inconsistent anchors")
        pin = digest([versions, sorted(origin.groups), training.ids, audit.ids,
                      sorted(origin.facts), tolerance, mapping.tolist(), q.tolist(),
                      x0.tolist(), y0.tolist(), radius])
        return cls(tuple(versions), origin, pin, tuple(x0), tuple(y0),
                   tuple(map(tuple, q)), tuple(map(tuple, mapping)), radius, worst, tolerance)

    def transfer(self, value, *, versions, withdrawn=()):
        if tuple(versions) != self.versions or self.origin.groups.intersection(withdrawn):
            raise Unresolved("stale alignment")
        x = np.asarray(value, float)
        if x.shape != (len(self.x0),) or not np.isfinite(x).all():
            raise ValueError("invalid input")
        q = np.asarray(self.q)
        code = (x-self.x0) @ q
        loss = float(np.linalg.norm(x-self.x0-code@q.T))
        if loss > self.tolerance or np.linalg.norm(code) > self.radius+self.tolerance:
            raise Unresolved("outside local frame")
        return tuple(self.y0 + code@self.mapping), loss, self.error
