"""Grow a dimensionless product basis under an inverse response link."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .evolution import _context, _coordinates, _groups, _invert, _solve
from .offspring import Family


def products(degree):
    """Breadth-first product closure. Canonical exponents merge xy and yx."""
    if type(degree) is not int or degree not in (3, 4):
        raise ValueError("unsupported polynomial depth")
    level = {(0, 0)}
    terms = [(0, 0)]
    for _ in range(degree):
        level = {(i+a, j+b) for i, j in level for a, b in ((1, 0), (0, 1))}
        terms.extend(sorted(level, reverse=True))
    return tuple(terms)


LINKS = (1., 0., .5, -1.)
RECIPES = tuple((degree, power) for degree in (3, 4) for power in LINKS)


def table(z, degree):
    return np.column_stack([z[:, 0]**i*z[:, 1]**j for i, j in products(degree)])


@dataclass(frozen=True)
class Program:
    recipe: tuple
    center: tuple
    scale: tuple
    amplitude: float
    coefficients: tuple

    def __post_init__(self):
        if (self.recipe not in RECIPES or len(self.center) != 2 or len(self.scale) != 2
                or min(self.scale) <= 0 or self.amplitude == 0
                or len(self.coefficients) != len(products(self.recipe[0]))
                or not np.isfinite((*self.center, *self.scale, self.amplitude,
                                    *self.coefficients)).all()):
            raise ValueError("invalid compound definition")

    @property
    def cap_sign(self):
        return 1 if self.amplitude > 0 else -1

    @property
    def limit(self):
        return 2*abs(self.amplitude)

    @property
    def key(self):
        return digest(["compound.15", vars(self)])

    def predict(self, x):
        degree, power = self.recipe
        q = table((x-self.center)/self.scale, degree) @ self.coefficients
        return self.amplitude*_invert(q, power)


def complexity(m):
    if m is None:
        return 0
    return len(m.coefficients)+len(getattr(m, "second", ()))


@dataclass(frozen=True)
class Synthesis(Family):
    base: str
    searched: tuple

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "key", digest(["synthesis.15", self.key, self.base, self.searched]))

    @property
    def attempts(self):
        return sum(len(group) for group in self.searched)


def synthesize(base, recipes=RECIPES):
    """No measurement beyond the opening. The caller supplies distinct recipes."""
    if (getattr(base, "vocabulary", None) is not None or not isinstance(recipes, tuple)
            or len(set(recipes)) != len(recipes) or any(r not in RECIPES for r in recipes)):
        raise ValueError("use a local base and unique compound recipes")
    _context(base)  # canonical role units before centering each dimension
    floor = (.1*base.archive.parent.chart.tolerance)**2
    models, ledger = [], []
    for (x, y), previous in zip(_groups(base), base.models):
        coords = _coordinates(x, y)

        def loss(m):
            if m is None:
                return np.inf
            mse = float(np.mean((m.predict(x)-y)**2))
            return len(x)*np.log(max(floor, mse))+complexity(m)*np.log(len(x))

        chosen, best = previous, loss(previous)
        trials = []
        if coords and len(y) >= 20:
            c, s, a = coords
            u = y/a
            for degree, power in recipes:
                terms = products(degree)
                if len(y) < 2*len(terms):
                    continue
                trials.append((degree, power))
                phi = table((x-c)/s, degree)
                transformed = np.log(u) if power == 0 else u**power
                # Weight by the slope of the inverse link so that small
                # deviations are compared in the original response units.
                weights = u**(1-power)
                coef = _solve(phi*weights[:, None], transformed*weights)
                if coef is None:
                    continue
                candidate = Program((degree, power), tuple(c.tolist()), tuple(s.tolist()),
                                    a, tuple(coef.tolist()))
                value = loss(candidate)
                if value < best:
                    chosen, best = candidate, value
        models.append(chosen)
        ledger.append(tuple(trials))
    return Synthesis(base.archive, base.mode, base.groups, tuple(models),
                     base.scale, base.radius, base.key, tuple(ledger))
