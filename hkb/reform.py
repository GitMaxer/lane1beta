"""When rival mechanisms fail together, compose their disagreement explicitly."""
from dataclasses import dataclass
from itertools import permutations
import numpy as np
from .core import digest
from .temporal import Concept, rms
from .theories import FIT, Search


@dataclass(frozen=True)
class Contrast:
    primary: Concept
    rival: Concept
    operation: str

    def key(self, basis):
        return digest(["hkb.contrast.1", self.primary.key(basis), self.rival.key(basis),
                       self.operation])

    def evaluate(self, states):
        delta = self.primary.evaluate(states)-self.rival.evaluate(states)
        if self.operation == "absolute":
            return abs(delta)
        if self.operation == "square":
            return delta**2
        if self.operation == "cube":
            return delta**3
        raise ValueError("unknown transformation")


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
