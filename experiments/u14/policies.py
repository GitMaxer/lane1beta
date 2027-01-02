"""Four equal-budget probing strategies, each with a paired domain ablation."""
import json
from hkb.offspring import discover_children
from hkb.sampling import Review, POLICIES
from ..u13.stress import Shift
from ..u13.worlds import World
from .paired import probe, outcome, aggregate

CASES = ("gaussian", "ring", "overlap", "ramp", "stable", "after_probes", "late", "rare", "noise")


def prepare(seed, kind):
    w = (Shift if kind in ("gaussian", "ring", "ramp", "stable", "after_probes")
         else World)(seed, kind)
    family = discover_children(w.archive(), mode="flexible")
    review = Review.audit(family, w.block(1), w.block(2))
    offer = w.block(3).sample
    arms = {}
    for method in POLICIES:
        decision = probe(review, offer, method, seed+19)
        arms[method] = decision
        arms[method+"_local"] = decision.restrict()
    return w, arms


def run():
    paired = {kind: [] for kind in CASES}
    for seed in range(14000, 14012):
        for kind in CASES:
            w, locked = prepare(seed, kind)
            if kind == "stable":
                stable = {k: d.key for k, d in locked.items()}
            if kind == "after_probes" and stable != {k: d.key for k, d in locked.items()}:
                raise ValueError("hidden change known before scoring")
            paired[kind].append(outcome(seed, locked, w.block(4)))
    return aggregate(paired, "targeted")


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
