"""When several settings have always co-varied, intervene where the surviving laws disagree."""

from collections import Counter

import numpy as np

from .learner import Explorer, review
from .model import TOLERANCE
from .observations import CONDITIONS, Request
from .world import World


def disputed(seed):
    w = World(seed)
    agent = Explorer(w.state[w.train], len(w.names), seed=seed + 319).run(w.sample, 96)
    audit = review(agent, w.state[w.review], w.sample)
    return [
        i
        for i, v in enumerate(audit)
        if v.status in ("failed_prediction", "conflict", "unexplained")
    ]


def challenge(seed, port, policy, operable, limit):
    w = World(seed)
    experiment = w.auxiliary(port, operable)
    a, b, _ = w.switches
    paired = [c for c in CONDITIONS if c[a] == c[b]]
    rng = np.random.default_rng(seed + 817)
    learner = Explorer(
        w.state[w.train],
        1,
        seed=seed + 411,
        policy="random" if policy == "random" else "active",
    )

    def record(k):
        q = Request(0, w.state[rng.choice(w.train)], paired[k % len(paired)])
        learner.observe(experiment(q, f"fit-{k}"))

    for i in range(20):
        record(i)
    before = learner.models[0]
    if policy == "linked":
        for i in range(20, 20 + limit):
            record(i)
    else:
        learner.run(experiment, 20 + limit)
    cuts = sum(
        r.request.condition[a] != r.request.condition[b] for r, *_ in learner.log[20:]
    )
    decision = review(learner, w.state[w.review], experiment)[0]
    released = decision.status == "verified"
    gate = decision.proposal.gate if released else None
    out = Counter(
        n=1,
        initial_tie=int(len(before.viable) > 1),
        extra=len(learner.log) - 20,
        separated=cuts,
        opened=int(released),
        correct_gate=int(released and operable and gate == a),
        shadow=int(released and gate == b),
        verified_queries=0,
        correct=0,
        queries=0,
    )
    if operable:
        for c in CONDITIONS:
            if c[a] == c[b]:
                continue
            out["queries"] += len(w.test)
            if released:
                target = w.state[w.step(port, w.test, c, hidden=c[a])]
                pred = decision.proposal.law(c).apply(w.state[w.test])
                out["verified_queries"] += len(target)
                out["correct"] += int(
                    (np.linalg.norm(target - pred, axis=1) <= TOLERANCE).sum()
                )
    return out


def diagnose(seeds):
    cases = [(seed, i) for seed in seeds for i in disputed(seed)]
    result = {}
    for operable in (True, False):
        for policy in ("linked", "random", "active"):
            label = ("operable" if operable else "independent") + "_" + policy
            result[label] = {}
            for limit in (1, 4, 8):
                out = Counter()
                for seed, port in cases:
                    out.update(challenge(seed, port, policy, operable, limit))
                result[label][str(limit)] = dict(out)
    return {"disputed": [list(x) for x in cases], "totals": result}
