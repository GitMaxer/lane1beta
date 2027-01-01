"""When rival mechanisms fail together, compose their disagreement explicitly."""
from dataclasses import dataclass
from itertools import permutations
import numpy as np
from .core import digest
from .temporal import Concept, evolve, rms
from .theories import FIT, FILTER_LAGS, MAX_DECAY, Search, _Regression, fit_filters
from .screen import filter_supports


@dataclass(frozen=True)
class Contrast:
    primary: Concept
    rival: Concept
    operation: str
    delay: int = 0
    decay: float = 0.

    def __post_init__(self):
        if (self.operation not in ("absolute", "square", "cube") or type(self.delay) is not int
                or self.delay < 0 or not 0 <= self.decay < 1):
            raise ValueError("invalid contrast")

    def key(self, basis):
        raw = digest(["hkb.contrast.1", self.primary.key(basis), self.rival.key(basis),
                      self.operation])
        if self.delay or self.decay:
            return digest(["hkb.filter.1", raw, self.delay, self.decay])
        return raw

    def evaluate(self, states):
        delta = self.primary.evaluate(states)-self.rival.evaluate(states)
        if self.operation == "absolute":
            raw = abs(delta)
        elif self.operation == "square":
            raw = delta**2
        else:
            raw = delta**3
        return evolve(raw, self.delay, self.decay) if self.delay or self.decay else raw


@dataclass(frozen=True)
class Composition:
    core: int
    concept: Contrast
    coefficients: tuple
    error: float

    def key(self, basis):
        return digest([basis.modes[self.core].key, self.concept.key(basis), self.coefficients])

    def predict(self, states):
        bias, gain, direct, correction = self.coefficients
        return (bias+gain*states[..., self.core]+direct*self.concept.primary.evaluate(states)
                +correction*self.concept.evaluate(states))


def select(states, rivals, policy, seed):
    if policy == "random":
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(34,)))
        return tuple(rng.choice(len(states), min(2, len(states)), replace=False).tolist())
    # Choose the commands from predictions alone, before seeing either answer.
    values = np.array([m.predict(states) for m in rivals])
    energy = np.mean(np.var(values, axis=0), axis=-1)
    return tuple(np.argsort(-energy, kind="stable")[:2].tolist())


def compose(states, y, rivals):
    """Fit the old law plus an innovation. No answer from refutation is used."""
    if len(rivals) > 12:
        return Search("capacity", (), ())
    features = {m.concept: m.concept.evaluate(states) for m in rivals}
    scored = []
    count = 0
    for a, b in permutations(rivals, 2):
        for op in ("absolute", "square", "cube"):
            count += 1
            term = Contrast(a.concept, b.concept, op)
            x = np.column_stack((np.ones(y.size), states[..., a.core].ravel(),
                                 features[a.concept].ravel(), term.evaluate(states).ravel()))
            coef, _, rank, _ = np.linalg.lstsq(x, y.ravel(), rcond=1e-8)
            if rank != x.shape[1]:
                continue
            err = rms(x@coef-y.ravel())
            scored.append(Composition(a.core, term, tuple(coef.tolist()), err))
    best = min((m.error for m in scored), default=None)
    winners = tuple(m for m in scored if m.error <= min(FIT, best+.00075))
    return Search("contrast", winners, (("contrast", count, best),))


def extend_contrasts(states, y, rivals, static, operations, *, screened=False):
    """Reuse a previously admitted difference operator in a new temporal law."""
    if static.family != "contrast" or static.alternatives or not operations:
        return static
    operations = sorted(set(operations))
    scores = []
    count = checks = 0
    for a, b in permutations(rivals, 2):
        reg = _Regression(states, y, a.core, direct=a.concept.evaluate(states))
        if np.linalg.matrix_rank(reg.x, tol=1e-8) != reg.x.shape[1]:
            continue
        raw = np.stack([Contrast(a.concept, b.concept, op).evaluate(states)
                        for op in operations], axis=-1)
        supports = None
        if screened:
            supports, checked = filter_supports(y, states[..., a.core], a.concept.evaluate(states),
                                                raw, tolerance=FIT, lags=FILTER_LAGS,
                                                max_decay=MAX_DECAY)
            checks += checked
            if not supports:
                continue
        for j, lag, rate, coef, error in fit_filters(reg, raw, supports=supports):
            term = Contrast(a.concept, b.concept, operations[j], lag, rate)
            scores.append(Composition(a.core, term, coef, error))
        count += reg.count
    best = min((m.error for m in scores), default=None)
    winners = tuple(m for m in scores if m.error <= min(FIT, best+.00075))
    trials = static.trials
    if screened:
        trials += (("relaxed_bound", checks, None),)
    return Search("filtered_contrast", winners,
                  trials+(("filtered_contrast", count, best),))
