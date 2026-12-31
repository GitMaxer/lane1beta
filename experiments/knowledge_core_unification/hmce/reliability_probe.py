"""Fresh replication with a paired-win gate and a larger independent-coordinate control."""

from __future__ import annotations

from collections import Counter

from .operators import SpaceGraph
from .quadratic_probe import compare
from .space_probe import _data

SEEDS = (5501, 5519, 5527)
POLICIES = {
    "gain": {"quadratic": True},
    "consistent": {"quadratic": True, "consistent": True},
}


def evaluate():
    result = compare(SEEDS, POLICIES)
    counters = {arm: Counter() for arm in POLICIES}
    stress = []
    for seed in range(5600, 5660):
        for k in (4, 6, 8):
            f, c, _, _, _ = _data(seed, "independent", k)
            for name, policy in POLICIES.items():
                model = SpaceGraph(f, c, neighborhood=True, shared=True, **policy)
                accepted = [
                    e for e in model.links.values() if e.status.startswith("validated")
                ]
                counts = dict(Counter(e.status for e in model.links.values()))
                counters[name].update(
                    books=1,
                    affected=int(bool(accepted)),
                    links=len(model.links),
                    accepted=len(accepted),
                )
                stress.append({"seed": seed, "k": k, "arm": name, "links": counts})
    result["stress"] = {
        "seeds": [5600, 5659],
        "arms": {k: dict(v) for k, v in counters.items()},
    }
    result["runs"]["stress"] = stress
    return result
