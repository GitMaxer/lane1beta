"""Distributed relation benchmark without any one-to-one transition.

Each input atom sends half its mass down two branches. Ordered composition
spreads it over four. The fitter only receives unordered input and output sets.
"""
from __future__ import annotations

import numpy as np

from .relation_learning import Pair, learn


def distributed(seed, width, *, robust=False):
    rng = np.random.default_rng(seed)
    grid = rng.permutation(width).reshape(-1, 4)
    a, b = rng.permutation(len(grid)), rng.permutation(len(grid))
    truth = {}
    learned = {}
    details = {}
    for op in ("a", "b", "c", "d"):
        law = np.zeros((width, width))
        for g, row in enumerate(grid):
            for i, x in enumerate(row):
                targets = {
                    "a": grid[a[g], 2*(i//2):2*(i//2)+2],
                    "b": grid[b[g], i % 2::2],
                    "c": grid[b[a[g]]],
                    "d": grid[a[b[g]]],
                }[op]
                law[x, targets] = 1 / len(targets)
        truth[op] = law
        train, valid = [], []
        for batch in range(8):
            # Each exposure uses four different groups. Fit never sees
            # individual input/output correspondences or generator indices.
            order = np.stack([rng.permutation(row) for row in grid])
            for x in order.T:
                blocks = rng.permutation(x).reshape(-1, 4)
                for src in blocks:
                    dst = np.flatnonzero(law[src].sum(axis=0))
                    group = "train" if batch < 6 else "validate"
                    record = Pair(tuple(sorted(map(int, src))), tuple(map(int, dst)),
                                  (group+"1", group+"2"))
                    (train if batch < 6 else valid).append(record)
        fit = learn(width, train, valid, robust=robust)
        details[op] = dict(status=fit.status, train=fit.train, validation=fit.validation,
                           mean_tv=fit.mean_tv, worst_tv=fit.worst_tv)
        if fit.kernel is not None:
            learned[op] = fit.kernel.dense()
            details[op].update(bytes=len(fit.kernel.payload),
                               point_mass=fit.kernel.destinations is not None)

    assert np.array_equal(truth["a"] @ truth["b"], truth["c"])
    assert np.array_equal(truth["b"] @ truth["a"], truth["d"])
    paths = {}
    if len(learned) == 4:
        for i, j, k in [("a", "b", "c"), ("b", "a", "d")]:
            result = learned[i] @ learned[j]
            tv = np.abs(result - truth[k]).sum(axis=1)/2
            scores = {p: float(np.abs(result-m).sum(axis=1).mean()/2)
                      for p, m in learned.items()}
            paths[i+j] = dict(basis_states=width, max_tv=float(tv.max()),
                              mean_tv=float(tv.mean()), scores=scores,
                              equal_at_1e_5=int((tv <= 1e-5).sum()))
    return dict(seed=seed, width=width, operators=details, ordered=paths)
