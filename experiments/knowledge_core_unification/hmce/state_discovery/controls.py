"""Adversarial controls and the previous independent rare-switch failure."""

from collections import Counter
from copy import copy

import numpy as np

from ..active_causality.learner import Explorer, review
from ..active_causality.model import TOLERANCE
from ..active_causality.observations import CONDITIONS
from ..active_causality.stress import late
from ..active_causality.world import World
from .recovery import Interaction, Recovery
from .sandbox import CONTROLS, START, TRAIN


def contrast(stream, start, rng, q, model, recent, scores):
    left, right = map(int, rng.choice(CONTROLS, 2, replace=False))
    suffix = tuple(map(int, rng.integers(CONTROLS, size=3)))
    words = [(left, right, *suffix), (right, left, *suffix)]
    predictions = {"history": [], "suffix": [], "markov": []}
    for word in words:
        predictions["history"].append(model.project(word, q))
        choices = copy(recent).predict(word)
        for name in ("markov", "suffix"):
            predictions[name].append(model.bank[choices[name]].apply(q.state))
    target = [stream.counterfactual(start, word, q) for word in words]
    scores["contrast_total"] += 1
    if np.linalg.norm(target[0] - target[1]) <= 2 * TOLERANCE:
        return
    scores["contrast_distinct"] += 1
    for name, pair in predictions.items():
        scores["contrast_" + name] += int(
            all(
                y is not None and np.linalg.norm(y - t) <= TOLERANCE
                for y, t in zip(pair, target, strict=True)
            )
        )


def legacy():
    """Replay the previous experiment unchanged. Then attempt separate qualification.

    Only previously verified rare ports are eligible for recovery. No historical
    predictive command exists here. The extra command stream is independent noise.
    """
    totals = Counter()
    runs = {}
    original = late()
    for seed in range(6101, 6125):
        row = Counter()
        w = World(seed, rare=True)
        agent = Explorer(
            w.state[w.train], len(w.names), seed=seed + 319, policy="hybrid"
        ).run(w.sample, 96)
        priors = review(agent, w.state[w.review], w.sample, reserve=96 - len(agent.log))
        port = w.names.index("latent")
        prior = priors[port]
        if prior.status == "verified":
            previous = set(w.used)
            rng = np.random.default_rng(seed + 11)
            history = []
            for i in range(START):
                audit = i >= TRAIN
                idx = rng.choice(w.review if audit else w.train)
                q = w.request(port, idx, CONDITIONS[i % len(CONDITIONS)])
                actions = (int(rng.integers(CONTROLS)),)
                history.append(
                    Interaction(actions, w.sample(q, f"legacy-{i}", audit=audit))
                )
            model = Recovery(
                prior, history[:TRAIN], controls=CONTROLS, previous=previous, horizon=0
            )
            if model.status == "candidate":
                model.review(history[TRAIN:])
            row["status_" + model.status] += 1
            row["extra_pairs"] += START
        else:
            row["no_prior"] += 1
        runs[str(seed)] = dict(row)
        totals.update(row)
    return {"runs": runs, "totals": dict(totals), "original": original["totals"]}
