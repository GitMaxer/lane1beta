"""Identify recurring forward effects in 64D without mode or action labels."""

import numpy as np

from ..active_causality.model import TOLERANCE, Forward, fit_part
from .automaton import MAX_STATES


def compatible(bank, x, y):
    if y is None:
        return (1 << len(bank)) - 1
    return sum(
        1 << i
        for i, law in enumerate(bank)
        if np.linalg.norm(law.apply(x) - y) <= TOLERANCE
    )


def covers(law, x):
    c = law.chart
    return np.linalg.norm(c.decode(c.encode(x)) - x) <= 0.12


def consensus(chart, x, y, rng):
    """Fit on a small subset, expand its consensus set, then require excitation."""
    design = np.column_stack((chart.encode(x), np.ones(len(x))))
    target = chart.encode(y)
    d = chart.dim
    best = None
    size = 0
    for _ in range(384):
        take = rng.choice(len(x), d + 2, replace=False)
        coef, _, rank, _ = np.linalg.lstsq(design[take], target[take], rcond=0.01)
        if rank != d + 1:
            continue
        selected = np.linalg.norm(design @ coef - target, axis=1) <= TOLERANCE
        count = int(selected.sum())
        if count <= size or count < d + 3:
            continue
        fit = fit_part(design[selected], target[selected])
        if not fit.complete:
            continue
        law = Forward.fit(chart, fit.coef, False)
        good = np.linalg.norm(law.apply(x) - y, axis=1) <= TOLERANCE
        if good.sum() > size:
            size, best = int(good.sum()), good
        if size == len(x):
            break
    if best is None or size < d + 3:
        return None
    fit = fit_part(design[best], target[best])
    return Forward.fit(chart, fit.coef, False) if fit.complete else None


def discover(original, observations):
    """Keep the original object at slot zero. Unexplained rows veto discovery."""
    rows = [(x, y) for x, y in observations if y is not None]
    bank = [original]
    if not rows:
        return tuple(bank), "no_evidence"
    x, y = map(np.stack, zip(*rows, strict=True))
    rng = np.random.default_rng(42)
    while True:
        unknown = np.linalg.norm(bank[-1].apply(x) - y, axis=1) > TOLERANCE
        x, y = x[unknown], y[unknown]
        if not len(x):
            return tuple(bank), "candidate"
        d = original.chart.dim
        if len(bank) >= MAX_STATES or len(x) < d + 3:
            return tuple(bank), "unexplained"
        law = consensus(original.chart, x, y, rng)
        if (
            law is None
            or (np.linalg.norm(law.apply(x) - y, axis=1) <= TOLERANCE).sum() < d + 3
        ):
            return tuple(bank), "unexplained"
        bank.append(law)


def confirm(law, predicted):
    """Only observations assigned BEFORE seeing their outcomes enter this check."""
    if len(predicted) < law.chart.dim + 3:
        return "short_review"
    x, y = map(np.stack, zip(*predicted, strict=True))
    z = law.chart.encode(x)
    design = np.column_stack((z, np.ones(len(z))))
    if not fit_part(design, law.chart.encode(y)).complete:
        return "weak_review"
    if law.rank < law.chart.dim:
        a, b = np.triu_indices(len(x), 1)
        apart = np.linalg.norm(x[a] - x[b], axis=1) > 0.6
        together = np.linalg.norm(y[a] - y[b], axis=1) < 0.075
        if not (apart & together).any():
            return "loss_unconfirmed"
    return "verified"
