"""Rebind a contrast learned in a first world inside an unfamiliar delayed law."""
from dataclasses import replace
from collections import Counter
import json
import numpy as np
from hkb import TemporalMemory, inquire_dynamics
from hkb.reform import Contrast
from .lab import Lab, PORTS, _state
from .reform import DisagreementLab

OPS = ("square", "cube", "absolute")


class Successor(Lab):
    def __init__(self, seed, shape):
        super().__init__(seed, "product", release=1)
        self.b, self.c = self.c, self.b
        self.shape = shape
        self.extra = -self.rng(9).choice([-1., 1.])*.44
        rng = self.rng(10, 1)
        fresh = self._commands(rng, 16, True)
        fresh[rng.choice(16, 3, replace=False)] = self._commands(rng, 3)
        self.schedule = replace(self.schedule, revision=fresh)

    def _outputs(self, x, stage):
        signal, pickup = super()._outputs(x, stage)
        a, _, b, c = self._latent(x)
        delta = a*(b-c)
        change = {"square": delta**2, "cube": delta**3, "absolute": abs(delta)}[self.shape]
        signal[:, 0] += self.extra*_state(change, self.lag, self.decay)
        return signal, pickup

    def correct(self, d):
        if not self.basis_correct(d) or not isinstance(d.accepted.concept, Contrast):
            return False
        term = d.accepted.concept

        def mode(i):
            m = d.basis.modes[i]
            return PORTS.index(m.port), m.order

        def direct(t, j):
            return (not t.delay and not t.decay
                    and sorted(map(mode, t.factors)) == sorted(((self.a, 0), (j, 0))))
        return bool(mode(d.accepted.core) == (self.a, 0) and term.operation == self.shape
                    and direct(term.primary, self.b) and direct(term.rival, self.c)
                    and term.delay == self.lag and abs(term.decay-self.decay) <= .05)


def trial(seed, shape):
    w = Successor(seed, shape)
    decisions = {}
    held = {}
    for key, op in (("transfer", shape), ("mismatch", OPS[(OPS.index(shape)+1) % len(OPS)])):
        a = DisagreementLab(seed, op)
        first = TemporalMemory().learn(a.schedule, a.read, seed=seed)
        second = first.learn(w.schedule, w.read, seed=seed, transfer=True)
        decisions[key] = second.history[-1]
        held[key] = second.without(a.rig.sources[0].name).resolve(w.rig) is None
    for key, strategy in (("static", "active"), ("full", "exhaustive")):
        decisions[key] = inquire_dynamics(w.schedule, w.read, seed=seed, reform=strategy)
    x, y = w.hidden()
    rows = {}
    for name, d in decisions.items():
        anchor = decisions["static"]
        if (d.errors, d.question, d.new_questions) != (anchor.errors, anchor.question,
                                                      anchor.new_questions):
            raise ValueError("unpaired disagreement")
        prediction = d.forecast(x) if d.accepted else np.zeros_like(y)
        trials = d.search.trials + (d.reconsidered.trials if d.reconsidered else ())
        rows[name] = dict(status=d.status, exact=w.correct(d), reused=bool(d.recalled),
                          withdrawn=held.get(name), fits=sum(n for _, n, _ in trials),
                          cost=sum(r[3] for r in d.trace), mae=float(np.mean(abs(y-prediction))))
    return dict(seed=seed, shape=shape, results=rows)


def run():
    paired = [trial(seed, shape) for shape in OPS for seed in range(10600, 10612)]
    summary = {}
    for name in paired[0]["results"]:
        batch = [r["results"][name] for r in paired]
        summary[name] = dict(status=dict(Counter(r["status"] for r in batch)),
                             exact=sum(r["exact"] for r in batch),
                             wrong=sum(r["status"] == "conditional" and not r["exact"]
                                       for r in batch),
                             fits=sum(r["fits"] for r in batch), cost=sum(r["cost"] for r in batch),
                             mae=float(np.mean([r["mae"] for r in batch])))
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
