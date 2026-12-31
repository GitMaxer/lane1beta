"""Cross-fit the 64x64 transformation without letting an observation vote for itself."""

from dataclasses import replace

import numpy as np

from .geometry import D, Geometry, geometry, training_weights


def partitions(axis, groups, seed):
    """Hold out one complete source per category at a time."""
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
