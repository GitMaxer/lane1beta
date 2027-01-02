"""Prices and hard prohibitions, with and without voluntary stopping."""
import json
from time import perf_counter
import numpy as np
from hkb.refutation import explore
from hkb.temporal import rms
from hkb.theories import FIT
from hkb.witness import Source
from .frontier import CASES, World, scores
from .tiles import panel

METHODS = ("cover", "adaptive", "variance", "stop")
FIELDS = ("cost", "queries", "surprises", "tested", "stopped", "raw_rms",
          "coverage", "wrong", "rms")


def trial(seed, kind, methods=METHODS):
    w = World(seed, kind)
    rng = np.random.default_rng(seed+99)
    price = rng.integers(1, 5, size=len(w.menu))
    available = rng.random(len(w.menu)) >= .15
    plans = {}
    for method in methods:
        calls = []

        def read(i):
            assert available[i] and i not in calls
            calls.append(i)
            assert price[calls].sum() <= 24
            return w.truth(w.menu[[i]])[0]+w.noise[i]

        plans[method] = explore(w.opening, w.menu, Source("probes"), read,
                                policy="variance" if method in ("stop", "stable") else method,
                                stable=method == "stable",
                                cost=price, available=available, budget=24,
                                floor=.001*FIT**2 if method in ("stop", "stable") else 0.)
        assert plans[method].indices == tuple(calls)
    a, b = plans["stop"], plans["variance"]
    assert a.indices == b.indices[:len(a.indices)]
    if "stable" in plans:
        assert plans["stable"].indices == b.indices[:len(plans["stable"].indices)]
    core = w.witness(1, False)
    ring = panel(w, "a"), panel(w, "b")
    decisions = {k: p.verify(core, ring, partition=True) for k, p in plans.items()}
    _, (x, y) = w.test()
    results = {}
    for method, d in decisions.items():
        p = d.plan
        pred = d.read(x, units=w.opening.units, mode="lab")[0]
        results[method] = (p.cost, len(p.indices), len(p.surprises), p.tested, p.stopped,
                           rms(p.candidate.predict(x)-y), *scores(pred, y))
    return results


def summarize(rows, methods=METHODS):
    summary = {}
    for method in methods:
        r = [dict(zip(FIELDS, row[method])) for row in rows]
        metrics = {k: sum(q[k] for q in r) for k in ("cost", "queries", "tested")}
        metrics.update(stopped=sum(q["stopped"] in ("low_gain", "stable") for q in r),
                       detected=sum(q["surprises"] > 0 for q in r),
                       empty=sum(q["rms"] is None for q in r))
        for k in ("raw_rms", "coverage", "wrong", "rms"):
            v = [q[k] for q in r if q[k] is not None]
            metrics[k] = float(np.mean(v)) if v else None
        summary[method] = metrics
    return summary


def run(first=12500, methods=METHODS):
    start = perf_counter()
    paired = {k: [trial(seed, k, methods) for seed in range(first, first+20)] for k in CASES[:-1]}
    summary = {k: summarize(rows, methods) for k, rows in paired.items()}
    summary["accessible"] = summarize(sum(paired.values(), []), methods)
    return dict(fields=FIELDS, summary=summary, paired=paired, seconds=perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
