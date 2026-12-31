"""Fit within-axis neighbors on independent raw training windows only."""

from itertools import permutations

import numpy as np

from ..microfield.geometry import VERTICES
from .schema import _ref
from .zones import _average, _cycle, _moments, _quality, _reduce, _window


def fit_neighbors(observations):
    """Use (candidate, group, (signed_values, known_mask)) training triples.

    Maximize the sum of discriminative covariance scores on an undirected
    eight-cycle. Fix the smallest vertex and break reversal ties by slot ID.
    No coordinates or candidate labels are permuted in the resulting bank.
    """
    if type(observations) is not tuple or not 2 <= len(observations) <= 4096:
        raise ValueError("bounded tuple of training groups required")
    groups = set()
    index = {}
    labels = []
    for name, group, _ in observations:
        _ref(name)
        _ref(group)
        if group in groups:
            raise ValueError("repeated group")
        groups.add(group)
        labels.append(index.setdefault(name, len(index)))
    ids = np.array(labels)
    slots = np.arange(64).reshape(8, 8)
    # Offsets 1..4 cover all 28 unordered edges per axis. The diameters
    # occur in both directions. The maximum over coordinates is symmetric.
    targets = [np.roll(slots, -d, axis=1).ravel() for d in range(1, 5)]
    values = np.empty((4, len(ids), 64, 4))
    valid = np.empty(values.shape[:-1], dtype=bool)
    for i, (_, _, window) in enumerate(observations):
        p, m = _window(*window)
        points = p @ _reduce(3) @ VERTICES
        for d, dest in enumerate(targets):
            _, _, values[d, i], valid[d, i] = _moments(points, m, dest)

    scores = np.zeros((64, 64))
    src = slots.ravel()
    for dest, rows, observed in zip(targets, values, valid, strict=True):
        means, supported = _average(rows, observed, ids, len(index))
        merit = _quality(rows, observed, means, supported, ids, 4.0).max(1) / 4
        scores[src, dest] = scores[dest, src] = np.where(merit > 0.001, merit, 0)
    tours = np.array(
        [(0, *tail) for tail in permutations(range(1, 8)) if tail[0] < tail[-1]]
    )
    next_slot = np.empty(64, dtype=np.uint8)
    for axis in slots:
        a = axis[tours]
        b = np.roll(a, -1, axis=1)
        best = np.argmax(scores[a, b].sum(1))
        next_slot[a[best]] = b[best]
    return _cycle(next_slot)
