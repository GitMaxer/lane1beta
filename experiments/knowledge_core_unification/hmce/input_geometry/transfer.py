"""Cross-fit the 64x64 transformation without letting an observation vote for itself."""

from dataclasses import replace

import numpy as np

from .geometry import D, Geometry, geometry, training_weights


def partitions(axis, groups, seed):
    """Hold out one complete source per category at a time."""
    axis, groups = map(np.asarray, (axis, groups))
    if (axis.ndim != 1 or groups.shape != axis.shape
            or axis.dtype.kind not in "iu" or groups.dtype.kind not in "iuUS"
            or set(axis) != set(range(D))):
        raise ValueError("each observation needs a category and source group")
    _, ids = np.unique(groups, return_inverse=True)
    minimum = np.full(ids.max() + 1, D)
    maximum = np.full(ids.max() + 1, -1)
    np.minimum.at(minimum, ids, axis)
    np.maximum.at(maximum, ids, axis)
    if np.any(minimum != maximum):
        raise ValueError("a source group cannot span categories")
    rng = np.random.default_rng(seed)
    held = np.full(len(axis), -1)
    count = None
    for i in range(D):
        ids = np.unique(groups[axis == i])
        if count is None:
            count = len(ids)
        if count < 3 or len(ids) != count:
            raise ValueError(
                "need the same number of groups per category, at least three"
            )
        for fold, g in enumerate(rng.permutation(ids)):
            held[(axis == i) & (groups == g)] = fold
    if np.any(held < 0):
        raise ValueError("unknown category")
    return held


def fit_transfer(cues, axis, state, groups, *, seed=57617):
    """One full field, three alternative read matrices. Calibrate independently before use."""
    axis, state, groups = map(np.asarray, (axis, state, groups))
    base = Geometry.fit(cues, axis, state, groups, retain_length=True)
    split = partitions(axis, groups, seed)
    x = base.field.integrate(cues)[:, :D]
    out = np.empty_like(x)

    def inputs(mask):
        return [cues[i] for i in np.flatnonzero(mask)]

    for k in np.unique(split):
        train = split != k
        partial = Geometry.fit(inputs(train), axis[train], state[train], groups[train])
        if partial.fit_groups.intersection(groups[~train]):
            raise ValueError("held source used in event field")
        out[~train] = partial.field.integrate(inputs(~train))[:, :D]

    y = np.eye(D)[axis]
    w = training_weights(axis, state, groups)
    independent = geometry(out, y, w, 1.0)
    mixed = geometry(np.vstack((x, out)), np.vstack((y, y)), np.tile(w * 0.5, 2), 1.0)
    return {
        "standard": base,
        "excluded": replace(base, matrix=independent),
        "mixed": replace(base, matrix=mixed),
    }
