"""Induce a context coordinate by alternating residual assignment on training only."""
import numpy as np


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((np.ones(len(x)), x, x[:, i]*x[:, j]))


def _plane(z, positive):
    # Closest point of the convex hull of signed augmented observations to 0.
    # A nonzero separating normal also estimates the offset in the last slot.
    signed = np.column_stack((z, np.ones(len(z))))*np.where(positive, 1., -1.)[:, None]
    normal = signed.mean(0)
    for _ in range(512):
        margin = signed@normal
        extreme = signed[margin.argmin()]
        step = extreme-normal
        norm = step@step
        if norm < 1e-14:
            break
        fraction = min(1., -step@normal/norm)
        if fraction <= 1e-10:
            break
        normal += fraction*step
    return normal


def oblique(x, y, starts):
    """Fit two local functions, then infer which linear combination separates them."""
    center, scale = x.mean(0), x.std(0)
    if np.min(scale) <= 1e-10:
        return
    z = (x-center)/scale
    table = quadratic(z)
    seen = set()
    for cut in starts:
        group = cut.regions(x).astype(bool)
        for _ in range(12):
            if min(group.sum(), (~group).sum()) <= table.shape[1]+2:
                break
            loss = []
            for part in (~group, group):
                beta = np.linalg.lstsq(table[part], y[part], rcond=1e-8)[0]
                loss.append(np.sum((table@beta-y)**2, axis=1))
            proposed = loss[1] < loss[0]
            if np.array_equal(group, proposed):
                break
            group = proposed
        if min(group.sum(), (~group).sum()) < len(x)//5:
            continue
        normal = _plane(z, group)
        direction = normal[:-1]/scale
        length = np.linalg.norm(direction)
        if length < 1e-8:
            continue
        threshold = float((direction@center-normal[-1])/length)
        direction = direction/length
        mask = x@direction > threshold
        # Reject residual clusters without a credible gate observable at query time.
        if (mask != group).mean() > .04 or mask.tobytes() in seen:
            continue
        seen.add(mask.tobytes())
        yield type(cut)(None, threshold, tuple(direction.tolist()))
