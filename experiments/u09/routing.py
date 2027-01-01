"""Registered follow-up. Counterbalance contact assignments on new seeds."""
from collections import Counter
import json
from hkb import investigate_mechanism
from .world import World

POLICIES = ("fixed", "random", "cyclic")


def trial(seed, fault):
    world = World(seed, fault=fault, switch=True)
    rows = {}
    for method in POLICIES:
        d = investigate_mechanism(world.rig, world.read, seed=seed, routing=method)
        outcome = ("abstain" if not d.accepted else
                   "exact" if d.accepted.structure == world.truth else "wrong")
        rows[method] = dict(outcome=outcome, status=d.status, exposures=d.exposures,
                            routes=d.routes, conflicts=d.conflicts)
    return rows


def run():
    data, summary = {}, {}
    for name in ("clean", "ghost", "double", "upstream"):
        batch = [trial(seed, None if name == "clean" else name) for seed in range(9300, 9320)]
        data[name] = batch
        summary[name] = {
            m: dict(outcomes=dict(Counter(r[m]["outcome"] for r in batch)),
                    cost=sum(r[m]["exposures"] for r in batch),
                    conflicts=sum(r[m]["conflicts"] for r in batch)) for m in POLICIES}
    return dict(summary=summary, paired=data)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
