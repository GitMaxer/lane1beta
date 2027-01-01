"""Grow an expression vocabulary only after observing a prediction failure."""
from dataclasses import dataclass
from itertools import combinations_with_replacement
import numpy as np
from .temporal import Concept, Explanation, evolve, rms
from .witness import Unresolved

FIT = .003
FILTER_LAGS = 5
MAX_DECAY = .94


@dataclass(frozen=True)
class Search:
    family: str
    alternatives: tuple
    trials: tuple  # family, number of fitted expressions, best training RMS


def primitive(states, y):
    """Select the original one-coordinate explanation on the opening only."""
    choices = []
    for i in range(states.shape[-1]):
        x = np.column_stack((np.ones(y.size), states[..., i].ravel()))
        coef, _, rank, _ = np.linalg.lstsq(x, y.ravel(), rcond=1e-10)
        if rank == 2:
            choices.append(Explanation(i, None, (*coef.tolist(), 0.), rms(x@coef-y.ravel())))
    if not choices:
        raise Unresolved("no_excitation")
    return min(choices, key=lambda a: a.error)


def exploration(basis, opening, menu):
    """Excite dormant products that were absent from the observed support."""
    seed = basis.project(opening)
    new = basis.project(menu)
    score = np.zeros(len(menu))
    for a, b in combinations_with_replacement(range(len(basis.modes)), 2):
        before = rms(seed[..., a]*seed[..., b])
        after = np.sqrt(np.mean((new[..., a]*new[..., b])**2, axis=1))
        score += np.maximum(after-before, 0.)**2/(.01+before)
    return tuple(np.argsort(-score, kind="stable").tolist())


class _Regression:
    """Profile out the intercept and original mode for all candidate columns."""
    def __init__(self, x, y, core, direct=None):
        self.core = core
        self.x = np.column_stack((np.ones(y.size), x[..., core].ravel()))
        if direct is not None:
            self.x = np.column_stack((self.x, direct.ravel()))
        self.y = y.ravel()
        self.inverse = np.linalg.pinv(self.x)
        self.initial = self.inverse@self.y
        self.residual = self.y-self.x@self.initial
        self.count = 0

    def fit(self, candidates):
        self.count += candidates.shape[-1]
        z = candidates.reshape(len(self.y), -1)
        projection = self.inverse@z
        z = z-self.x@projection
        norm = np.sum(z*z, axis=0)
        valid = norm > 1e-9
        weight = (self.residual@z)/np.maximum(norm, 1e-9)
        coefs = self.initial[:, None]-projection*weight
        err = np.sqrt(np.mean((self.residual[:, None]-z*weight)**2, axis=0))
        err[~valid] = np.inf
        return err, np.vstack((coefs, weight)).T


def fit_filters(reg, raw, *, supports=None):
    """Profile a lagged recurrence and refine the best distinct supports."""
    scores = []
    for decay in np.linspace(0., .9, 10):
        smooth = evolve(raw, 0, float(decay))
        for lag in range(FILTER_LAGS):
            indices = [j for j in range(raw.shape[-1])
                       if supports is None or (j, lag) in supports]
            if not indices:
                continue
            feature = np.roll(smooth, lag, axis=1)
            feature[:, :lag] = 0.
            if len(indices) != raw.shape[-1]:
                feature = feature[..., indices]
            errors, _ = reg.fit(feature)
            scores.extend((float(e), j, lag, float(decay)) for j, e in zip(indices, errors)
                          if np.isfinite(e))
    selected = {}
    for _, j, lag, decay in sorted(scores):
        selected.setdefault((j, lag), decay)
        if len(selected) == 16:
            break
    if not selected:
        return []
    columns = np.array([j for j, _ in selected])
    p = np.array(list(selected.values()))
    source = raw[..., columns].copy()
    for i, (_, lag) in enumerate(selected):
        if lag:
            source[:, lag:, i] = source[:, :-lag, i].copy()
            source[:, :lag, i] = 0.
    # A pure delay and a continuous decay share one support. Each column
    # follows its own refinement path without accessing a validation answer.
    for step in (.02, .004, .0008):
        grid = np.clip(p[:, None]+step*np.arange(-3, 4), 0., MAX_DECAY)
        expanded = evolve(np.repeat(source, 7, axis=-1), 0, grid.ravel())
        err, _ = reg.fit(expanded)
        p = grid[np.arange(len(p)), np.argmin(err.reshape(-1, 7), axis=1)]
    err, coef = reg.fit(evolve(source, 0, p))
    result = []
    for i, (j, lag) in enumerate(selected):
        if np.isfinite(err[i]):
            result.append((j, lag, round(float(p[i]), 6), tuple(coef[i].tolist()), float(err[i])))
    return result


def grow(states, y, original, *, depth=3, prior=()):
    """No broadening a surviving law for a marginal improvement in fit."""
    if depth not in (0, 1, 2, 3):
        raise ValueError("invalid vocabulary depth")
    before = rms(original.predict(states)-y)
    log = [("original", 1, before)]
    if before <= FIT:
        return Search("original", (original,), tuple(log))
    if depth == 0:
        return Search("outside", (), tuple(log))
    reg = _Regression(states, y, original.core)
    if prior:
        # Reuse an operator, never the assignment of the old winning port.
        # Re-open every binding of that arity to the new modes.
        templates = {(len(c.factors), c.delay, c.decay) for c in prior}
        proposals = [Concept(f, lag, p) for arity, lag, p in sorted(templates)
                     for f in combinations_with_replacement(range(states.shape[-1]), arity)]
        z = np.stack([c.evaluate(states) for c in proposals], axis=-1)
        error, coef = reg.fit(z)
        best = min(error)
        log.append(("recall", len(proposals), float(best) if np.isfinite(best) else None))
        options = tuple(Explanation(original.core, c, tuple(coef[i].tolist()), float(error[i]))
                        for i, c in enumerate(proposals) if error[i] <= min(FIT, best+.00075))
        if options:
            return Search("recalled", options, tuple(log))
    factors = []
    for level, family in enumerate(("product", "cubic", "recurrence"), 1):
        if level > depth:
            break
        start = reg.count
        if level < 3:
            fresh = list(combinations_with_replacement(range(states.shape[-1]), level+1))
            factors.extend(fresh)
            raw = np.stack([Concept(f).evaluate(states) for f in fresh], axis=-1)
            err, coef = reg.fit(raw)
            options = [Explanation(original.core, Concept(f), tuple(coef[i].tolist()), float(err[i]))
                       for i, f in enumerate(fresh) if np.isfinite(err[i])]
        else:
            factors += [(i,) for i in range(states.shape[-1])]
            raw = np.stack([Concept(f).evaluate(states) for f in factors], axis=-1)
            options = [Explanation(reg.core, Concept(factors[j], lag, rate), coef, error)
                       for j, lag, rate, coef, error in fit_filters(reg, raw)]
        best = min((o.error for o in options), default=None)
        log.append((family, reg.count-start, best))
        if best is not None and best <= FIT:
            # Keep all near-optimal explanations on distinct supports.
            models = {}
            for o in sorted(options, key=lambda m: m.error):
                if o.error <= min(FIT, best+.00075):
                    models.setdefault((o.concept.factors, o.concept.delay), o)
            return Search(family, tuple(models.values()), tuple(log))
    return Search("outside", (), tuple(log))


def choose(states, alternatives, seed, policy):
    """Select a complete history before its answer exists in the learner."""
    if policy == "random":
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(33,)))
        return int(rng.integers(len(states)))
    if policy != "active":
        raise ValueError("unknown choice policy")
    forecasts = np.array([m.predict(states) for m in alternatives])
    disagreement = np.sqrt(np.mean(forecasts.var(axis=0), axis=-1))
    return int(np.argmax(disagreement)) if max(disagreement) > FIT else None
