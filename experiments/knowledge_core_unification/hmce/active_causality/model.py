"""Estimate forward affine response in an observed subspace without imposing invertibility."""

from dataclasses import dataclass

import numpy as np

from ..consequences.operators import polar
from ..discovery import frozen
from .observations import CONDITIONS, vector

TOLERANCE = 0.085
RANK_FLOOR = 0.075


@dataclass(frozen=True, eq=False)
class Chart:
    center: np.ndarray
    basis: np.ndarray

    @classmethod
    def learn(cls, states):
        x = np.stack([vector(s) for s in states])
        center = x.mean(0)
        _, singular, vt = np.linalg.svd(x - center, full_matrices=False)
        dim = int((singular > 0.02 * singular[0]).sum())
        if not 1 <= dim <= 8 or singular[0] < 1e-6:
            raise ValueError("unsupported intrinsic dimension")
        return cls(frozen(center), frozen(vt[:dim].T))

    @property
    def dim(self):
        return self.basis.shape[1]

    def encode(self, x):
        return (x - self.center) @ self.basis

    def decode(self, z):
        return z @ self.basis.T + self.center


@dataclass(frozen=True, eq=False)
class Forward:
    chart: Chart
    matrix: np.ndarray
    bias: np.ndarray
    rank: int

    @classmethod
    def fit(cls, chart, coef, orthogonal):
        m = coef[:-1]
        if orthogonal:
            m = polar(m)
        u, s, vt = np.linalg.svd(m)
        keep = s >= RANK_FLOOR
        return cls(
            chart, frozen((u * (s * keep)) @ vt), frozen(coef[-1]), int(keep.sum())
        )

    def apply(self, x):
        return self.chart.decode(self.chart.encode(x) @ self.matrix + self.bias)

    def collision_pair(self, states):
        # Seek widely separated states whose predicted images approach each other.
        a, b = np.triu_indices(len(states), 1)
        dz = self.chart.encode(states)
        dx = dz[a] - dz[b]
        dist = np.linalg.norm(dx, axis=1)
        valid = dist > 0.6
        if not valid.any():
            return None
        ratio = np.linalg.norm(dx @ self.matrix, axis=1) / np.maximum(dist, 1e-10)
        k = np.argmin(np.where(valid, ratio, np.inf))
        return int(a[k]), int(b[k])


@dataclass(frozen=True, eq=False)
class Candidate:
    gate: int | None
    laws: tuple[Forward, ...]

    def law(self, condition):
        return self.laws[0 if self.gate is None or condition[self.gate] < 0 else 1]


@dataclass(frozen=True, eq=False)
class Fit:
    coef: np.ndarray
    uncertainty: np.ndarray
    residual: np.ndarray
    complete: bool


def fit_part(x, y):
    # A small ridge is used only for the planner's uncertainty. An unsupported
    # input direction must not be interpreted as a zero-output direction.
    gram = x.T @ x
    uncertainty = np.linalg.inv(gram + 0.02 * np.eye(gram.shape[0]))
    coef, _, rank, s = np.linalg.lstsq(x, y, rcond=0.01)
    residual = np.linalg.norm(x @ coef - y, axis=1)
    complete = bool(len(x) >= x.shape[1] + 2 and rank == x.shape[1] and s[-1] > 0.22)
    return Fit(coef, uncertainty, residual, complete)


class Hypothesis:
    def __init__(self, x, y, conditions, gate):
        self.gate = gate
        sides = (
            [np.ones(len(x), bool)]
            if gate is None
            else [conditions[:, gate] == i for i in (-1, 1)]
        )
        self.parts = [fit_part(x[k], y[k]) for k in sides]
        self.errors = np.zeros(len(x))
        for k, part in zip(sides, self.parts, strict=True):
            self.errors[k] = part.residual
        self.viable = self.errors.max(initial=0.0) <= TOLERANCE
        self.ready = self.viable and all(p.complete for p in self.parts)
        if gate is None:
            self.ready = self.ready and all(
                (conditions == sign).sum(0).min() >= 2 for sign in (-1, 1)
            )

    def resolve(self, chart, orthogonal):
        if not self.ready:
            raise ValueError("missing coverage or contradictory data")
        return Candidate(
            self.gate, tuple(Forward.fit(chart, p.coef, orthogonal) for p in self.parts)
        )

    def prospective(self, grid):
        choice = (
            np.zeros(len(CONDITIONS), int)
            if self.gate is None
            else (np.array(CONDITIONS)[:, self.gate] > 0).astype(int)
        )
        means = np.stack([grid @ p.coef for p in self.parts])
        var = np.stack([((grid @ p.uncertainty) * grid).sum(1) for p in self.parts])
        return means[choice], var[choice]


class Search:
    """One action's evidence. Its next query depends only on measured transitions."""

    def __init__(self, chart, rows, *, split=True, orthogonal=False):
        self.candidate = None
        self.repeat = None
        self.status = "exploring"
        self.viable = []
        self.rows = rows
        n = len(rows)
        x = np.array([chart.encode(q.state) for q, _ in rows]).reshape(n, chart.dim)
        x = np.column_stack([x, np.ones(n)])
        y = np.array([chart.encode(v) for _, v in rows]).reshape(n, chart.dim)
        condition = np.array([q.condition for q, _ in rows]).reshape(n, 3)
        seen = {}
        for q, value in rows:
            if q.key in seen and np.linalg.norm(seen[q.key] - value) > 2 * TOLERANCE:
                self.status = "conflict"
                return
            seen[q.key] = value
        hypotheses = [
            Hypothesis(x, y, condition, g)
            for g in ((None, 0, 1, 2) if split else (None,))
        ]
        self.viable = [h for h in hypotheses if h.viable]
        if not self.viable:
            # Falsify the best remaining explanation by probing its largest error.
            h = min(hypotheses, key=lambda r: np.sum(r.errors**2))
            if n - len(seen) >= 4:
                self.status = "unexplained"
            else:
                self.repeat = rows[int(np.argmax(h.errors))][0]
            return
        best = self.viable[0]
        if best.ready and (best.gate is None or len(self.viable) == 1):
            self.candidate = best.resolve(chart, orthogonal)
            self.status = "shared" if best.gate is None else "split"

    def next(self, grid):
        if self.repeat is not None:
            return self.repeat, "retest"
        if not self.viable:
            raise ValueError("unresolved contradiction")
        options = [h.prospective(grid) for h in self.viable]
        estimates = np.stack([m for m, _ in options])
        variance = np.mean([v for _, v in options], axis=0)
        disagreement = np.var(estimates, axis=0).sum(-1)
        scores = np.log1p(variance) + disagreement
        return scores, "disagreement" if disagreement.max() > 0.05 else "coverage"
