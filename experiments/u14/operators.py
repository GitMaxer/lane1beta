"""One induction set and held-out environments with unseen response families."""
from dataclasses import replace
import json
import numpy as np
from hkb.evolution import evolve_family, generalize, Profile
from hkb.offspring import Evidence, discover_children
from hkb.sampling import Review
from hkb.witness import Source
from ..u13.worlds import World
from .paired import aggregate, outcome, probe, TRAIN

TRAINING = ("gaussian", "ring", "squared")
CASES = TRAINING+("rational", "flat", "overlap", "late", "noise")


class Surface(World):
    """No kind, principal directions or latent amplitudes go to the learner."""
    def __init__(self, seed, kind):
        super().__init__(seed, kind)
        # U13 reuses channel names across worlds. Each fresh calibration is
        # independent here, with a different seed and its own instrument set.
        self.prefix = "lab%d." % seed
        chart = self.parent.chart
        origin = replace(chart.origin, groups=frozenset(self.prefix+k for k in chart.origin.groups))
        self.parent = replace(self.parent, chart=replace(chart, origin=origin))
        g = np.random.default_rng(seed+173)
        self.widths = g.uniform(.70, .97), g.uniform(.43, .64)
        self.hole, self.wall = g.uniform(.80, 1.02), g.uniform(.28, .40)

    def signal(self, x, stage, rng):
        if self.kind not in TRAINING+("rational", "flat"):
            return super().signal(x, stage, rng)
        u, v = (x-self.center).T/self.radius
        c, s = self.direction
        p, q = (c*u+s*v)/self.widths[0], (-s*u+c*v)/self.widths[1]
        radius2 = p**2+q**2
        if self.kind == "ring":
            shape = np.maximum(0., 1-((np.hypot(u, v)-self.hole)/self.wall)**2)
        elif self.kind == "gaussian":
            shape = np.exp(-radius2/2)
        elif self.kind == "squared":
            shape = np.maximum(0., 1-radius2/3)**2
        elif self.kind == "rational":
            shape = 1/(1+radius2)
        else:
            shape = np.exp(-((p/1.45)**4+(q/1.45)**4))
        return self.amplitude*shape

    def block(self, stage, size=32):
        data = super().block(stage, size).sample
        return Evidence(replace(data, source=Source(self.prefix+data.source.name)))


def name(model):
    if isinstance(model, Profile):
        return list(model.operation)
    return "legacy" if model else None


def learn():
    results, logs = [], []
    for i, seed in enumerate(range(14100, 14112)):
        w = Surface(seed, TRAINING[i % 3])
        f = evolve_family(discover_children(w.archive(), mode="flexible"))
        decision = f.audit(w.block(1), w.block(2))
        results.append(decision)
        logs.append(dict(seed=seed, kind=w.kind, groups=len(f.groups),
                         assigned=[name(m) for m in f.models],
                         approved=[name(c.operator) for c in decision.children]))
    return generalize(results), logs


def prepare(seed, kind, book):
    w = Surface(seed, kind)
    f = discover_children(w.archive(), mode="flexible")
    families = dict(independent=f, pooled=evolve_family(f, method="pooled", vocabulary=book),
                    shared=evolve_family(f, method="shared", vocabulary=book),
                    free=evolve_family(f))
    a, b = w.block(1), w.block(2)
    reviews = {k: Review.audit(v, a, b) for k, v in families.items()}
    offer = w.block(3).sample
    locked = {k: probe(v, offer, "sequential", seed+19).restrict() for k, v in reviews.items()}
    return w, locked


def run():
    book, learning = learn()
    paired = {kind: [] for kind in CASES}
    for seed in range(14200, 14212):
        for kind in CASES:
            w, locked = prepare(seed, kind, book)
            row = outcome(seed, locked, w.block(4))
            for k, decision in locked.items():
                models = decision.decision.family.models
                row["arms"][k]["selected"] = [name(m) for m in models]
            paired[kind].append(row)
    result = aggregate(paired, "independent")
    result.update(learning=learning, definitions=[(d.operation, len(d.witnesses))
                                                for d in book.definitions],
                  training_cost=TRAIN*len(learning),
                  total_cost=result["summary"]["cost"]+TRAIN*len(learning))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
