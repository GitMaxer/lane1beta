"""Fresh specimens expose failures that short certification windows can miss."""

from collections import Counter

import numpy as np

from .learner import Explorer, review
from .model import TOLERANCE
from .monitor import Monitor
from .observations import CONDITIONS
from .world import World


def stream_trial(seed):
    w = World(seed, rare=True)
    agent = Explorer(
        w.state[w.train], len(w.names), seed=seed + 319, policy="hybrid"
    ).run(w.sample, 96)
    decisions = review(agent, w.state[w.review], w.sample, reserve=96 - len(agent.log))
    watch = Monitor(decisions, previous=w.used)
    result = Counter()
    for port, v in enumerate(decisions):
        label = "rare" if w.names[port] == "latent" else "stable"
        result[label + "_buttons"] += 1
        result[label + "_verified"] += int(v.status == "verified")
        for i, idx in enumerate(w.test[:64]):
            q = w.request(port, idx, CONDITIONS[i % len(CONDITIONS)])
            predictions = {
                "frozen": v.predict(q.state, q.condition),
                "monitor": watch.predict(q),
            }
            r = w.stream(q, f"live-{port}-{i}")
            target, _ = r.estimate()
            if target is None:
                result[label + "_unscored"] += 1
            else:
                result[label + "_n"] += 1
                for name, pred in predictions.items():
                    kind = (
                        "skipped"
                        if pred is None
                        else (
                            "correct"
                            if np.linalg.norm(pred - target) <= TOLERANCE
                            else "wrong"
                        )
                    )
                    result[f"{label}_{name}_{kind}"] += 1
            watch.observe(r)
            if watch.pending is not None:
                follow = w.stream(watch.pending, f"retest-{port}-{i}")
                result[label + "_repeat"] += 1
                result[label + "_" + watch.observe(follow)] += 1
    return dict(result)


def late():
    rows = {str(seed): stream_trial(seed) for seed in range(6101, 6125)}
    totals = Counter()
    for r in rows.values():
        totals.update(r)
    return {"runs": rows, "totals": dict(totals)}
