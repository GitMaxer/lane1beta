"""Plan discriminating controls from predictions, never from test readings."""
import numpy as np
from .formation import TOLERANCE


def sentinel(table, current, offset):
    """Cover as many changes as possible, then maximize the worst margin."""
    gaps = abs(table - (table[:, current]+offset)[:, None])
    if not offset:
        gaps = np.delete(gaps, current, axis=1)
    coverage = (gaps > TOLERANCE).sum(axis=1)
    return int(np.lexsort((np.arange(len(table)), -gaps.sum(axis=1).round(8),
                           -gaps.min(axis=1).round(8), -coverage))[0])


def confirmations(table, first, reading):
    """Search pairs jointly under the actual two-out-of-three decision rule.

    For each explanation consistent with the first reading, simulate both
    confirmations. Count alternatives which would survive the full panel.
    A newly fitted constant shift must agree with both fresh controls.
    """
    shift = reading-table[first, 0]
    offset = abs(shift) > TOLERANCE
    if offset:
        table = np.column_stack((table, table[:, 0]+shift))
    fits = abs(table[first]-reading) <= TOLERANCE
    plausible = np.flatnonzero(fits)
    if not len(plausible):
        plausible = np.arange(table.shape[1])
    ids = np.delete(np.arange(len(table)), first)
    a, b = np.triu_indices(len(ids), 1)
    diff = abs(table[ids][:, plausible, None] - table[ids][:, None, :])
    matches = diff <= TOLERANCE
    votes = matches[a].astype(int)+matches[b]+fits
    survives = votes >= 2
    if offset:
        survives[:, :, -1] = matches[a, :, -1] & matches[b, :, -1]
    competitors = plausible[:, None] != np.arange(table.shape[1])
    ties = (survives & competitors).sum(axis=2)
    # A rival that fit the first reading needs to miss BOTH confirmations.
    margin = np.where(fits, np.minimum(diff[a], diff[b]), np.maximum(diff[a], diff[b]))
    nearest = np.where(competitors, margin, np.inf).min(axis=(1, 2))
    order = np.lexsort((np.arange(len(a)), -nearest.round(8), ties.sum(axis=1),
                        ties.max(axis=1)))
    k = order[0]
    return [int(ids[a[k]]), int(ids[b[k]])]
