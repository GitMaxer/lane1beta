"""Common coordinates and finite, learned shift operators for U16."""
from dataclasses import dataclass
import numpy as np
from .core import digest
from .temporal import rms
from .witness import Unresolved


@dataclass(frozen=True)
class CommonAxis:
    """One linear equation for each view. Orientation and scale are conventions."""
    weights: tuple
    spectrum: tuple

    def project(self, views):
        if len(views) != len(self.weights):
            raise ValueError("view count changed")
        return np.column_stack([np.asarray(x) @ w for x, w in zip(views, self.weights)])


def common_basis(views):
    """Singular directions of a sum of projectors, before choosing rank."""
    matrices = tuple(np.asarray(x, dtype=float) for x in views)
    if (len(matrices) < 2 or any(x.ndim != 2 or x.shape[1] < 1 or
            len(x) != len(matrices[0]) or len(x) < 4*x.shape[1] or
            not np.isfinite(x).all() for x in matrices)):
        raise ValueError("aligned finite views with enough rows required")
    bases = []
    for x in matrices:
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        if s[0] < 1e-10:
            raise Unresolved("empty_view")
        bases.append(u[:, s > .01*s[0]])
    # The squared singular values of this concatenation are the eigenvalues
    # of the sum of projectors. No n by n array is needed.
    vectors, values, _ = np.linalg.svd(np.hstack(bases), full_matrices=False)
    spectrum = values**2/len(bases)
    return matrices, bases, vectors, spectrum


def intersection(views, *, single=False):
    """Estimate the common line without any target or recurrence information."""
    matrices, bases, vectors, spectrum = common_basis(views)
    if not single:
        if spectrum[0] < .9998:
            raise Unresolved("no_common_line")
        if spectrum[1] > .95:
            raise Unresolved("ambiguous_dimension")
    z = bases[0][:, 0].copy() if single else vectors[:, 0].copy()
    z *= np.sqrt(len(z))
    if z[np.argmax(abs(z))] < 0:
        z *= -1
    weights = tuple(tuple(np.linalg.lstsq(x, z, rcond=.01)[0].tolist()) for x in matrices)
    model = CommonAxis(weights, tuple(spectrum.tolist()))
    if not single and np.max(np.abs(model.project(matrices)-z[:, None])) > .06:
        raise Unresolved("inconsistent_projections")
    return model, z


HORIZON = 512


def _basis(step, count):
    """Linear map from the first r values to a complete r-step continuation."""
    r = len(step)
    result = np.empty((count, r))
    result[:r] = np.eye(r)
    for i in range(r, count):
        result[i] = step @ result[i-r:i]
    return result


@dataclass(frozen=True)
class Shift:
    """Fitted unary symbol U[n], in increasing lag-window order."""
    step: tuple
    initial: tuple

    def __post_init__(self):
        if (type(self.step) is not tuple or type(self.initial) is not tuple or
                not 1 <= len(self.step) == len(self.initial) <= 8 or
                not np.isfinite(self.step+self.initial).all() or
                max(abs(np.roots([1., *(-np.array(self.step[::-1]))]))) > 1.015):
            raise ValueError("invalid or unstable recurrence")

    @property
    def key(self):
        return digest(["shift.16", self.step, self.initial])

    def values(self, last):
        if type(last) is not int or not 0 <= last <= HORIZON:
            raise ValueError("outside the finite continuation")
        history = list(self.initial)
        for _ in range(len(history), last+1):
            history.append(sum(x*w for x, w in zip(history[-len(self.step):], self.step)))
        result = np.array(history[:last+1])
        if not np.isfinite(result).all() or np.max(abs(result)) > 8:
            raise Unresolved("unsafe_continuation")
        return result


def estimate_step(train, order):
    # Consecutive rows span two shifted copies of the same Krylov space.
    windows = np.lib.stride_tricks.sliding_window_view(train, len(train)//2)
    u, s, _ = np.linalg.svd(windows, full_matrices=False)
    if order >= len(s) or s[order-1] < 1e-6*s[0]:
        raise Unresolved("insufficient_rank")
    transition, _, rank, _ = np.linalg.lstsq(u[:-1, :order], u[1:, :order], rcond=1e-9)
    if rank != order or np.max(abs(np.linalg.eigvals(transition))) > 1.0149:
        raise Unresolved("unstable_step")
    return tuple((-np.poly(transition)[:0:-1]).tolist())


def _fit(step, train):
    basis = _basis(np.array(step), len(train))
    initial, _, rank, _ = np.linalg.lstsq(basis, train, rcond=1e-9)
    if rank < len(step):
        raise Unresolved("singular_initial_state")
    return Shift(step, tuple(initial.tolist()))


def induce(z, *, inherited=None):
    """Select on a withheld suffix, then fit the chosen order on the whole axis."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or not 8 <= len(z) <= 128 or not np.isfinite(z).all():
        raise ValueError("finite consecutive profile required")
    split = min(3*len(z)//4, len(z)-4)
    prefix = z[:split]
    orders = (len(inherited),) if inherited is not None else range(1, min(8, split//3)+1)
    for order in orders:
        if order > split-2:
            continue
        try:
            step = inherited if inherited is not None else estimate_step(prefix, order)
            first = _fit(step, prefix)
            trial = first.values(len(z)-1)
            if rms(trial[split:]-z[split:]) > .012 or rms(trial[:split]-prefix) > .012:
                continue
            final = _fit(step if inherited is not None else estimate_step(z, order), z)
            if rms(final.values(len(z)-1)-z) <= .012:
                return final
        except (Unresolved, np.linalg.LinAlgError):
            continue
    raise Unresolved("no_predictive_step")


@dataclass(frozen=True)
class Polynomial:
    coefficients: tuple

    def values(self, last):
        return np.clip(np.polynomial.polynomial.polyval(
            np.arange(last+1), self.coefficients), -8., 8.)


def quartic(z):
    """Control using the degree-four basis restricted to one port."""
    x = np.arange(len(z))
    coefficients = np.polynomial.polynomial.polyfit(x, z, 4)
    model = Polynomial(tuple(coefficients.tolist()))
    if rms(model.values(len(z)-1)-z) > .012:
        raise Unresolved("polynomial_mismatch")
    return model
