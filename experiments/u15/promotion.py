"""A new mix of hard cases after the first observed retention failure."""
from collections import Counter
import json
import numpy as np
from hkb.offspring import Evidence
from hkb.promotion import promote
from hkb.strategy import options, select_strategy
from hkb.validity import Sample
from hkb.witness import Source
from .study import TRAIN_COST
from .worlds import Field, train

KINDS = ("ring", "notch", "flat", "tilted", "double")
METHODS = ("ordinary", "recalled", "protected", "promotion")


class Followup(Field):
    def signal(self, x, stage, rng):
        if self.kind != "double":
            return super().signal(x, stage, rng)
        u, v = (x-self.center).T/self.radius
        c, s = self.direction
        p, q = c*u+s*v, -s*u+c*v
        return self.amplitude*np.exp(-.6*(p*p+q*q))*(abs(p) > .16)*(abs(q) > .18)

    def fresh(self, index):
        rng = self.rng_for(16, index)
        grid = np.indices((32, 32)).reshape(2, -1).T
        x = (grid+rng.random(grid.shape))/8-2
        rng.shuffle(x)
        y = self.law(x)+rng.normal(0., .0003, len(x))+self.signal(x, 3, rng)
        return Evidence(Sample.read(Source(self.prefix+"fresh"+str(index)), x, y))


def prepare(w, book):
    a, s = w.archive(), w.selection()
    current, limited = options(a, s), book.plan(a, s)
    policies = (select_strategy(current, fixed=("ordinary", "sequential"), protect=False),
                select_strategy(limited, protect=False), select_strategy(limited, history=book))
    audits = w.block(1), w.block(2)
    versions = []
    for i, strategy in enumerate(policies):
        offer = w.fresh(i).sample
        seen = []

        def read(index):
            seen.append(index)
            return offer.outputs[index]

        versions.append(strategy.run(audits, offer.inputs, offer.source, read, seed=w.seed+9))
        if len(set(seen)) != 4 or len(seen) != 4:
            raise ValueError("unexpected question cost")
    return promote(versions[0], versions[1:], w.fresh(3))


def trial(seed, kind, book):
    w = Followup(seed, kind)
    frozen = prepare(w, book)
    test = w.block(4)
    s = test.sample
    row = {}
    choices = [v.decision for v in frozen.versions]+[frozen.decision]
    for i, (name, d) in enumerate(zip(METHODS, choices)):
        report = d.transfer(test)
        y, _ = d.predict(s.inputs, units=s.units, mode=s.mode, probe=True)
        good = abs(s.outputs-y) <= w.parent.chart.tolerance
        if i == 0:
            previous = good
        states = [c.state for _, c in report.checks]
        row[name] = dict(k=len(report.credited), confirmed=states.count("passed"),
                         false=states.count("failed"), short=states.count("insufficient"),
                         lost=int(sum(previous & ~good)), gained=int(sum(~previous & good)),
                         applied=report.applied, broken=report.performance.broken,
                         mse=report.performance.rms_after**2)
    return dict(seed=seed, n=len(frozen.decision.family.archive.events),
                choice=METHODS[frozen.selected],
                safety=[(c.gained, c.lost, c.confirmed, c.eligible) for c in frozen.checks],
                indices=[v.index for v in frozen.versions], arms=row)


def summary(rows):
    n = sum(r["n"] for r in rows)
    d = dict(n=n, choice=dict(Counter(r["choice"] for r in rows)))
    for k in METHODS:
        obs = [r["arms"][k] for r in rows]
        m = {key: sum(q[key] for q in obs) for key in obs[0] if key != "mse"}
        m.update(rate=m["k"]/n, refused=len(rows)-m["confirmed"]-m["false"]-m["short"],
                 rms=float(np.sqrt(np.mean([q["mse"] for q in obs]))))
        d[k] = m
    return d


def run(book=None):
    if book is None:
        book = train()
    paired = {kind: [trial(seed, kind, book) for seed in range(15500, 15508)] for kind in KINDS}
    return dict(total_cost=TRAIN_COST*len(book.episodes)+6268*40,
                summary=summary(sum(paired.values(), [])),
                by_case={k: summary(v) for k, v in paired.items()}, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
