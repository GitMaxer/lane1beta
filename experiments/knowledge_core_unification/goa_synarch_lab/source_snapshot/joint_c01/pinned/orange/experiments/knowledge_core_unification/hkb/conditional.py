"""Bounded local chart for interactions not represented by one triangle product.

Only hard input vertices can train a conditional row. An omitted cell remains
unknown. No synthetic evidence or search over historical examples at read time.
"""
from __future__ import annotations

import struct
from itertools import combinations

import numpy as np

# target and two HMCE indices, fit/validation support, relative PRESS,
# 9 occurrence counts (also the support mask), two output masses per cell.
CELL = struct.Struct("<BBBHHHHf9H18f")


def _risk(cells, y, w):
    """Exact leave-one-occurrence-out loss for multiple 9-cell partitions."""
    offsets = 9 * np.arange(len(cells))[:, None]
    ids = cells + offsets

    def pool(v):
        return np.bincount(ids.ravel(), weights=np.broadcast_to(v, ids.shape).ravel(),
                           minlength=9 * len(cells))[ids]

    total = pool(w)
    remaining = total - w
    error = np.zeros(len(cells))
    for component in y.T:
        residual = (total * component - pool(w * component)) / np.maximum(remaining, 1e-12)
        error += (residual ** 2) @ w
    error[remaining.min(axis=1) < 1e-10] = np.inf
    return error


def select_cells(samples, indices, group_count, w, max_loss):
    # Axes with soft examples cannot be rounded silently to observed vertices.
    x = np.array([[v[i][1] for v, _, _ in samples] for i in indices])
    keep = (x.max(axis=2) == 1).all(axis=1)
    digits = x[keep].argmax(axis=2)
    axes = np.array(indices)[keep]
    variable = np.ptp(digits, axis=1) > 0
    axes, digits = axes[variable], digits[variable]
    if len(axes) < 2:
        return (), "no_gain"
    y = np.array([target[1] for _, target, _ in samples])
    baseline = w @ np.sum(((y - w @ y) / (1 - w[:, None]))**2, axis=1)
    if baseline < 1e-10:
        return (), "constant"
    candidates = np.array(list(combinations(range(len(axes)), 2)))
    block = max(1, 131072 // len(samples))
    risks = []
    for pos in range(0, len(candidates), block):
        i, j = candidates[pos:pos+block].T
        risks.append(_risk(3 * digits[i] + digits[j], y, w))
    relative = np.concatenate(risks) / baseline
    best = int(relative.argmin())
    if relative[best] > max_loss:
        return (), "no_gain"
    if np.count_nonzero(relative <= relative[best] + 1e-7) > 1:
        return (), "aliased_cells"
    a, b = candidates[best]
    codes = 3 * digits[a] + digits[b]
    counts = np.bincount(codes, minlength=9)
    means = np.zeros((9, 2))
    for k in np.flatnonzero(counts):
        use = codes == k
        means[k] = np.average(y[use, :2], weights=w[use], axis=0)
    return [(int(axes[a]), int(axes[b]), group_count, len(samples),
             0, 0, relative[best], *counts, *means.ravel())], None


def distribution(row, values):
    _, a, b = row[:3]
    if a not in values or b not in values:
        return None, "missing_input"
    joint = np.outer(values[a][1], values[b][1]).ravel()
    if any(w and not n for w, n in zip(joint, row[8:17], strict=True)):
        return None, "unseen_cell"
    first = np.array(row[17:]).reshape(9, 2)
    table = np.column_stack((first, np.maximum(0., 1 - first.sum(1))))
    p = joint @ table
    return p / p.sum(), None
