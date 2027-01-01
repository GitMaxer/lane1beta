"""Run an anonymous 64D experiment. Reveal the simulator names only after review."""

import argparse
import json

import numpy as np

from .learner import Explorer, review
from .observations import CONDITIONS
from .world import World


def demo(seed):
    w = World(seed)
    agent = Explorer(w.state[w.train], len(w.names), seed=seed + 319, policy="hybrid")
    agent.run(w.sample, 96)
    audit = []

    def record(q, group, *, audit=True):
        outcome = w.sample(q, group, audit=audit)
        sample, _ = outcome.estimate()
        log.append((q, sample))
        return outcome

    log = []
    reports = review(agent, w.state[w.review], record, reserve=96 - len(agent.log))
    for port, v in enumerate(reports):
        accepted = v.status == "verified"
        collision = []
        if accepted:
            for start in (CONDITIONS[0], CONDITIONS[-1]):
                trials = [
                    (q.state, vv)
                    for q, vv in log
                    if q.port == port and q.condition == start and vv is not None
                ]
                if v.proposal.law(start).rank == agent.chart.dim:
                    continue
                for i, (x, y) in enumerate(trials):
                    for z, t in trials[i + 1 :]:
                        dx, dy = np.linalg.norm(x - z), np.linalg.norm(y - t)
                        if dx > 0.6 and dy < 0.075:
                            collision.append(
                                {
                                    "condition": start,
                                    "distance_before": round(float(dx), 5),
                                    "distance_after": round(float(dy), 5),
                                    "inverse_refused": v.predict(y, start, inverse=True)
                                    is None,
                                }
                            )
        audit.append(
            {
                "port": port,
                "status": v.status,
                "action_after_review": w.names[port],
                "experiments": int(agent.counts[port]),
                "retries": v.retries,
                "gate": v.proposal.gate if accepted else None,
                "ranks": [op.rank for op in v.proposal.laws] if accepted else [],
                "witnesses": collision,
                "execution_permitted": v.execution_permitted,
            }
        )
    return {
        "seed": seed,
        "pairs": len(w.used),
        "search": len(agent.log),
        "review": len(log),
        "ports": audit,
        "retests": [
            {"group": r.group, "port": r.request.port, "status": status}
            for r, reason, _, _, status in agent.log
            if reason == "retest"
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4701)
    print(json.dumps(demo(parser.parse_args().seed), indent=2))
