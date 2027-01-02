"""Reopen the grammar only for groups still poorly explained on discovery."""
import json
from hkb.evolution import evolve_family, generalize
from hkb.offspring import discover_children
from hkb.sampling import Review
from .paired import aggregate, outcome, probe, TRAIN
from .operators import Surface, learn, name

KINDS = ("gaussian", "ring", "rational", "flat")


def extend(original):
    extra = []
    for i, seed in enumerate(range(14500, 14504)):
        w = Surface(seed, ("rational", "flat")[i % 2])
        f = evolve_family(discover_children(w.archive(), mode="flexible"))
        extra.append(f.audit(w.block(1), w.block(2)))
    return generalize(original.trials+tuple(extra))


def run():
    old, _ = learn()
    larger = extend(old)
    paired = {kind: [] for kind in KINDS}
    for seed in range(14400, 14408):
        for kind in KINDS:
            w = Surface(seed, kind)
            f = discover_children(w.archive(), mode="flexible")
            methods = dict(frozen=evolve_family(f, method="shared", vocabulary=old),
                           expanded=evolve_family(f, method="shared", vocabulary=larger),
                           adaptive=evolve_family(f, method="adaptive", vocabulary=larger),
                           free=evolve_family(f))
            a, b = w.block(1), w.block(2)
            reviews = {k: Review.audit(v, a, b) for k, v in methods.items()}
            offer = w.block(3).sample
            locked = {k: probe(v, offer, "sequential", seed+19).restrict()
                      for k, v in reviews.items()}
            row = outcome(seed, locked, w.block(4))
            for k, family in methods.items():
                row["arms"][k].update(attempts=sum(map(len, family.proposals)),
                                      selected=[name(m) for m in family.models])
            paired[kind].append(row)
    report = aggregate(paired, "frozen")
    for method in methods:
        report["summary"][method]["attempts"] = sum(row["arms"][method]["attempts"]
                                                     for rows in paired.values() for row in rows)
    report.update(definitions=[(d.operation, len(d.witnesses)) for d in larger.definitions],
                  added=[[name(c.operator) for c in d.children] for d in larger.trials[-4:]],
                  total_cost=report["summary"]["cost"]+TRAIN*len(larger.trials))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
