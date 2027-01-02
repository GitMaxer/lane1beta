"""Induce a two-input response operator, then certify it on the unit square."""
from dataclasses import dataclass
import numpy as np
from .compound import products
from .experimental import Gap

# Each feature is (denominator?, first exponent, second exponent).
NUM = tuple((0, i, j) for i, j in products(3) if i+j)
DEN = tuple((1, i, j) for _, i, j in NUM if i+j <= 2)
TERMS = NUM+DEN
LINEAR = ((), NUM[:1], NUM[1:2], NUM[:2])
FIT = .00018
DRIVE = .38


def basis(points, terms):
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("two finite inputs required")
    if len(terms) == 0:
        return np.empty((len(a), 0))
    x, y = a.T
    return np.column_stack([x**i*y**j for _, i, j in terms])


def reverse(terms):
    return tuple(sorted(((q, j, i) for q, i, j in terms), key=TERMS.index))


@dataclass(frozen=True)
class Response:
    terms: tuple
    coefficients: tuple

    def __post_init__(self):
        if (type(self.coefficients) is not tuple or type(self.terms) is not tuple
                or len(self.coefficients) != len(self.terms) or len(set(self.terms)) != len(self.terms)
                or not np.isfinite(self.coefficients).all()
                or any(t not in TERMS for t in self.terms)):
            raise ValueError("invalid operator")
        p, q, dp, dq = self.bounds()
        floor = 1.-q
        if floor <= .1:
            raise Gap("unsafe_denominator", "bound_denominator")
        if DRIVE+p/floor > 1. or dp/floor + p*dq/floor**2 >= .96:
            raise Gap("uncertified_feedback", "reduce_domain_or_identify_dynamics")

    def bounds(self):
        totals = [0., 0., 0., 0.]
        for (d, i, j), c in zip(self.terms, self.coefficients):
            totals[d] += abs(c)
            totals[d+2] += abs(c)*(i+j)
        return tuple(totals)

    @property
    def parents(self):
        return tuple(i for i in (0, 1) if any(t[i+1] for t in self.terms))

    def predict(self, u, v):
        p, q = 0., 1.
        for (d, i, j), c in zip(self.terms, self.coefficients):
            value = c*(u**i if i else 1.)*(v**j if j else 1.)
            if d:
                q = q+value
            else:
                p = p+value
        return p/q

    def values(self, points):
        a = np.asarray(points, dtype=float)
        if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() or np.max(abs(a)) > 1:
            raise ValueError("outside the certified square")
        return np.broadcast_to(self.predict(*a.T), (len(a),))


def _solve(table, y):
    if not table.shape[1]:
        return np.empty(0), 0
    weights, _, rank, _ = np.linalg.lstsq(table, y, rcond=1e-8)
    return weights, rank


def equation(points, y, terms):
    a = basis(points, terms)
    for k, (d, _, _) in enumerate(terms):
        if d:
            a[:, k] *= -y
    return a


def bind(points, y, terms):
    """Refit a symbolic skeleton, never its original coefficients."""
    if len(y) <= len(terms):
        return None
    y = np.asarray(y)
    table = equation(points, y, terms)
    w, rank = _solve(table, y)
    if rank != len(terms) or np.max(abs(table @ w-y)) > FIT:
        return None
    if np.any(abs(w) < FIT):
        return None
    model = Response(terms, tuple(w.tolist()))
    return model if np.max(abs(model.values(points)-y)) <= FIT else None


def invent(points, y):
    """Discover P = y Q by removing dispensable columns of a lifted system."""
    if len(y) < len(TERMS)+2:
        raise Gap("undersampled", "independent_clamp")
    y = np.asarray(y)
    table = equation(points, y, TERMS)
    keys = list(range(len(TERMS)))
    w, _ = _solve(table, y)
    if np.max(abs(table@w-y)) > FIT:
        raise Gap("outside_language", "new_response_family")
    # Keep a term only if deleting it and refitting breaks the observations.
    while keys:
        best = None
        for key in keys:
            remaining = [j for j in keys if j != key]
            x = table[:, remaining]
            w, _ = _solve(x, y)
            error = float(np.max(abs(x@w-y)))
            # P and Q may both be multiplied by a redundant factor. Remove
            # high denominator degrees first, before ranking residual noise.
            d, i, j = TERMS[key]
            priority = (-d, -i-j, error)
            if error <= FIT and (best is None or priority < best[0]):
                best = (priority, remaining)
        if best is None:
            break
        keys = best[1]
    result = bind(points, y, tuple(TERMS[i] for i in keys))
    if result is None:
        raise Gap("unresolved_terms", "independent_clamp")
    return result


def informative(points, choices):
    """Leverage on the monomial closure, without seeing any future responses."""
    terms = tuple((0, i, j) for i, j in products(4) if i+j)
    obs, menu = basis(points, terms), basis(choices, terms)
    inverse = np.linalg.inv(obs.T@obs + 1e-5*np.eye(len(terms)))
    return np.sum((menu@inverse)*menu, axis=1)
