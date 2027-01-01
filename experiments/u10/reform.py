"""Fresh worlds where every original explanation fails the same intervention."""
from dataclasses import replace
from collections import Counter
import json
import numpy as np
from hkb.timeline import inquire
from hkb.reform import Contrast
from .lab import Lab, PORTS

SHAPES = ("square", "cube", "absolute", "threshold")
METHODS = ("stop", "fixed", "random", "active")


class DisagreementLab(Lab):
    def __init__(self, seed, shape):
        super().__init__(seed, "product")
        self.shape = shape
        self.extra = self.rng(9).choice([-1., 1.])*.27
        rng = self.rng(10)
        future = self._commands(rng, 16, True)
        future[rng.choice(16, 3, replace=False)] = self._commands(rng, 3)
        self.schedule = replace(self.schedule, revision=future)

    def _outputs(self, x, stage):
        signal, pickup = super()._outputs(x, stage)
        a, _, b, c = self._latent(x)
        delta = a*(b-c)
        if self.shape == "square":
            change = delta*delta
        elif self.shape == "cube":
            change = delta*delta*delta
        elif self.shape == "absolute":
            change = np.abs(delta)
        else:
            change = (np.abs(delta) > .12).astype(float)
        signal[:, 0] += self.extra*change
        return signal, pickup

    def correct(self, d):
        if not self.basis_correct(d) or not isinstance(d.accepted.concept, Contrast):
            return False
        term = d.accepted.concept

        def matches(c, port):
            modes = [d.basis.modes[i] for i in c.factors]
            return (not c.delay and not c.decay and all(m.order == 0 for m in modes)
                    and sorted(PORTS.index(m.port) for m in modes) == sorted((self.a, port)))
        return bool(term.operation == self.shape and matches(term.primary, self.b)
                    and matches(term.rival, self.c) and not term.delay and not term.decay)


def trial(seed, shape):
    w = DisagreementLab(seed, shape)
    decisions = {m: inquire(w.schedule, w.read, seed=seed, reform=m) for m in METHODS}
    frozen = decisions["stop"]
    if any((d.errors, d.question, d.search) != (frozen.errors, frozen.question, frozen.search)
           for d in decisions.values()):
        raise ValueError("unpaired first refutation")
    x, y = w.hidden()
    results = {}
    for method, d in decisions.items():
        prediction = d.forecast(x) if d.accepted else np.zeros_like(y)
        results[method] = dict(status=d.status, exact=w.correct(d), selected=d.new_questions,
                               cost=sum(r[3] for r in d.trace),
                               mae=float(np.mean(abs(y-prediction))))
    return dict(seed=seed, question=frozen.question, errors=frozen.errors, results=results)


def run():
    paired, summary = {}, {}
    for shape in SHAPES:
        rows = [trial(seed, shape) for seed in range(10300, 10320)]
        paired[shape], summary[shape] = rows, {}
        for m in METHODS:
            result = [r["results"][m] for r in rows]
            summary[shape][m] = dict(status=dict(Counter(r["status"] for r in result)),
                                     exact=sum(r["exact"] for r in result),
                                     wrong=sum(r["status"] == "conditional" and not r["exact"]
                                               for r in result),
                                     cost=sum(r["cost"] for r in result),
                                     mae=float(np.mean([r["mae"] for r in result])))
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
