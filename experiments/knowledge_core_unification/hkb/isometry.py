"""HKB-06: learn a partial isometry on witnessed dense contrast states.

The learned factors belong to a mutable relation journal. No input/output
identity or answer embedding enters the fit. Only single transitions are seen.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .contract import require
from .superposition import basis

MAX_PAIRS = 512
MAX_RANK = 32
TOL = 1e-8


def state(field, width):
    """Subtract the neutral point of each active facet. Keep the layout separately."""
    h = basis(width)
    return sum(h[:, 3*i:3*i+3] @ (np.asarray(p) - 1/3) for i, p in field)


def unpack(z, layout):
    h = basis(len(z))
    p = (h[:, :192].T @ z).reshape(64, 3)
    active = np.zeros(64, bool)
    active[[i for i, _ in layout]] = True
    w = p[active] + 1/3
    if (np.max(np.abs(p[~active]), initial=0.) > TOL or
            np.min(w) < -TOL or np.max(np.abs(w.sum(axis=1)-1)) > TOL):
        return None
    w = np.maximum(w, 0.)
    return w / w.sum(axis=1, keepdims=True)


def _span(x):
    _, s, axes = np.linalg.svd(x, full_matrices=False)
    rank = int(np.sum(s > TOL))
    require(0 < rank <= MAX_RANK and s[rank-1] > 1e-5*s[0], "unsupported rank")
    return axes[:rank].T


def _frame(width, axes):
    # Two orthonormal zero-sum directions per known triangle. No learned
    # state in this basis. Synthesize only the columns in the witnessed support.
    columns = (3*np.asarray(axes)[:, None] + np.arange(3)).ravel()
    local = basis(width)[:, columns].reshape(width, len(axes), 3)
    a, b, c = local.transpose(2, 0, 1)
    return np.stack(((a-b)/np.sqrt(2.), (a+b-2*c)/np.sqrt(6.)), axis=2).reshape(width, -1)


@dataclass(frozen=True)
class Transfer:
    width: int
    rank: int
    factors: bytes
    radius: float
    retained: int
    worst: float
    axes: tuple = ()

    def frames(self):
        data = np.frombuffer(self.factors, dtype="<f8").reshape(-1, self.rank)
        if not self.axes:
            return data[:self.width], data[self.width:]
        left, right = self.axes
        split = 2*len(left)
        return (_frame(self.width, left) @ data[:split],
                _frame(self.width, right) @ data[split:])

    def apply(self, z, *, inverse=False):
        a, b = self.frames()
        if inverse:
            a, b = b, a
        t = a.T @ z
        if (not np.isfinite(t).all() or np.linalg.norm(z) > self.radius + TOL
                or np.linalg.norm(z - a @ t) > TOL):
            return None
        return b @ t


def fit(x, y, check_x, check_y, *, axes=()):
    """Consensus and orientation use train only. No relation is exposed before audit."""
    x, y, check_x, check_y = (np.asarray(m, float) for m in (x, y, check_x, check_y))
    require(x.ndim == check_x.ndim == 2 and x.shape == y.shape and check_x.shape == check_y.shape
            and x.shape[1] == check_x.shape[1] and x.shape[1] in (256, 512)
            and min(len(x), len(check_x)) >= 6 and len(x)+len(check_x) <= MAX_PAIRS
            and all(np.isfinite(m).all() for m in (x, y, check_x, check_y)), "pair budget")
    # A true isometry preserves the whole Gram matrix. Compare a pair to
    # OTHER pairs, not its own norm. A permutation preserves individual norms.
    agrees = np.abs(x @ x.T - y @ y.T) <= TOL
    np.fill_diagonal(agrees, False)
    keep = agrees.sum(axis=1) > (len(x)-1)/2
    require(keep.sum() > len(x)/2 and keep.sum() >= 6, "no majority isometry")
    x, y = x[keep], y[keep]
    a, b = _span(x), _span(y)
    rank = a.shape[1]
    require(rank == b.shape[1] and len(x) >= 2*rank, "rank or redundancy")
    # Thin orthogonal Procrustes. The cross product here is r by r, never D by D.
    u, _, vt = np.linalg.svd((x @ a).T @ (y @ b))
    left, right = a @ u, b @ vt.T
    if axes:
        require(len(axes) == 2 and all(ids and tuple(sorted(set(ids))) == ids
                and all(type(i) is int and 0 <= i < 64 for i in ids) for ids in axes),
                "typed support")
        left = _frame(x.shape[1], axes[0]).T @ left
        right = _frame(x.shape[1], axes[1]).T @ right
    factors = np.vstack((left, right)).astype("<f8").tobytes()
    radius = float(np.linalg.norm(x, axis=1).max())
    op = Transfer(x.shape[1], rank, factors, radius, len(x), 0., axes)
    require(_span(check_x).shape[1] == _span(check_y).shape[1] == rank,
            "incomplete validation span")
    worst = 0.
    for left, right in ((x, y), (check_x, check_y)):
        for v, w in zip(left, right, strict=True):
            f, r = op.apply(v), op.apply(w, inverse=True)
            require(f is not None and r is not None, "outside validated support")
            worst = max(worst, float(np.linalg.norm(f-w)), float(np.linalg.norm(r-v)))
    require(worst <= TOL, "inconsistent isometry")
    return replace(op, worst=worst)
