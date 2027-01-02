"""Two settings, independent checks and observationally equivalent new signals."""
from collections import Counter
import json
import numpy as np
from hkb.evolution import evolve_family
from hkb.offspring import Evidence, discover_children
from hkb.regimes import recheck
from hkb.sampling import Review
from hkb.validity import Sample
from hkb.witness import Source
from ..u13.worlds import World
from .paired import probe

KINDS = ("stable", "gaussian", "inverted", "second", "artifact", "noise")
N = 112+9*1024+4


class Regime(World):
    def block(self, stage, size=32):
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(stage, size)))
        grid = np.indices((size, size)).reshape(2, -1).T
        x = (grid+rng.random(grid.shape))*4/size-2
        rng.shuffle(x)
        u, v = (x-self.center).T/self.radius
        y = self.law(x)+rng.normal(0., .0003, len(x))
        now = stage in (3, 4, 5, 6, 9)
        effect = np.maximum(0., 1-u**2-v**2)
        if self.kind == "gaussian":
            effect = np.exp(-.5*((u/.86)**2+(v/.54)**2))
        elif self.kind == "inverted" and now:
            effect *= -1.
        old = y+self.amplitude*effect
        extra = .8*self.amplitude*np.maximum(0., 1-np.sum((x+1.6*self.center)**2, axis=1)/.4**2)
        if self.kind == "second" and now:
            old += extra
        if self.kind == "noise" and now:
            old += extra*rng.choice([-1., 1.], len(x))
        # The additive recording defect gives the same observations as a new field.
        if self.kind == "artifact" and now:
            old = old+extra
        return Evidence(Sample.read(Source("panel%d" % stage), x, old))


def prepare(seed, kind):
    w = Regime(seed, kind)
    f = discover_children(w.archive(), mode="flexible")
    refined = evolve_family(f)
    a, b = w.block(1), w.block(2)
    review = Review.audit(f, a, b)
    alternative = refined.audit(a, b)
    initial = probe(review, w.block(3).sample, "targeted", seed)
    frozen = recheck(initial, alternative, (w.block(7), w.block(8)), w.block(4),
                     (w.block(5), w.block(6)))
    return w, frozen


def trial(seed, kind):
    w, d = prepare(seed, kind)
    test = w.block(9)
    old = d.prior.decision.transfer(test)
    prediction = d.evaluate(test)
    return dict(seed=seed, status=d.status, alternatives=d.alternatives, chosen=d.selected,
                checks=d.checks, additional=d.emerging,
                before=old.performance.rms_after**2,
                after=float(np.mean((prediction-test.sample.outputs)**2))), d.key


def stats(rows):
    return dict(status=dict(Counter(r["status"] for r in rows)), cost=N*len(rows),
                before=float(np.sqrt(np.mean([r["before"] for r in rows]))),
                after=float(np.sqrt(np.mean([r["after"] for r in rows]))))


def run():
    paired = {k: [] for k in KINDS}
    for seed in range(14300, 14308):
        for kind in KINDS:
            row, key = trial(seed, kind)
            if kind == "second":
                second = key
            if kind == "artifact" and key != second:
                raise ValueError("lookalikes were not blinded")
            paired[kind].append(row)
    return dict(summary=stats(sum(paired.values(), [])),
                by_case={k: stats(rows) for k, rows in paired.items()}, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
