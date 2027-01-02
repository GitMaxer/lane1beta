"""Paired experiments. Only the simulator and scorer have access to the oracle."""
from time import perf_counter
import json
import numpy as np
from hkb.language import Language
from hkb.refutation import explore
from hkb.temporal import rms
from hkb.theories import FIT
from hkb.validity import Sample
from hkb.witness import Source

CASES = ("linear", "weak", "joint", "local", "blocked")
POLICIES = ("original", "eleven", "wide", "frozen", "random", "cover", "adaptive")
FIELDS = ("queries", "tested", "surprises", "center_coverage", "center_false", "center_rms",
          "outer_coverage", "outer_false", "outer_rms", "raw_outer_rms", "term", "extended")


class World:
    def __init__(self, seed, kind):
        self.kind, self.seed = kind, seed
        self.limit = 1 if kind == "blocked" else 2
        rng = np.random.default_rng(seed)
        self.bias, self.slope = rng.uniform(-.1, .1), rng.uniform(.25, .35)
        self.order = rng.permutation(2)
        self.peak = rng.choice([-1, 1], 2)*rng.uniform(1.28, 1.68, 2)
        self.rng = rng
        x = self.positions(48, 1)
        # Controlled apparatus settings include each axial limit, not test limits.
        x[:2, 0] = (-1., 1.)
        x[2:4, 1] = (-1., 1.)
        self.opening = self.sample("opening", x)
        self.menu = self.positions(512, self.limit)
        self.noise = rng.normal(0., .00015, len(self.menu))

    def positions(self, n, span, ring=False):
        x = self.rng.uniform(-span, span, (n, 2))
        if ring:
            while (inside := (abs(x) <= 1).all(axis=1)).any():
                x[inside] = self.rng.uniform(-span, span, (inside.sum(), 2))
        return x

    def truth(self, data):
        x, y = data[:, self.order].T
        value = self.bias+self.slope*x
        if self.kind in ("weak", "blocked"):
            return value+.00008*x**8
        if self.kind == "joint":
            return value+.00012*(x*y)**4
        if self.kind == "local":
            return value+.028*np.maximum(0., 1-np.sum((data-self.peak)**2, axis=1)/.4**2)
        return value

    def sample(self, name, x):
        y = self.truth(x)+self.rng.normal(0., .00015, len(x))
        return Sample.read(Source(name), x, y)

    def witness(self, span, ring):
        return tuple(self.sample(f"witness.{span}.{j}", self.positions(32, span, ring))
                     for j in range(2))

    def test(self):
        rng = np.random.default_rng(self.seed+50100)
        self.rng = rng
        center = self.positions(512, 1)
        outer = self.positions(512, rng.uniform(1.82, 2.), True)
        return ((center, self.truth(center)), (outer, self.truth(outer)))


def scores(pred, y):
    valid = np.isfinite(pred)
    error = pred[valid]-y[valid]
    return (float(valid.mean()), float(np.sum(abs(error) > FIT)/len(y)),
            float(rms(error)) if len(error) else None)


def trial(seed, kind, clocks):
    w = World(seed, kind)
    initial = w.opening
    plans = {}
    near = w.sample("near", w.positions(12, 1))
    wide = w.sample("wide", w.positions(60, w.limit))
    training = {"original": (initial.inputs, initial.outputs),
                "eleven": (initial.inputs+near.inputs, initial.outputs+near.outputs),
                "wide": (wide.inputs, wide.outputs)}
    for policy in POLICIES[3:]:
        seen = []

        def read(i):
            assert i not in seen
            seen.append(i)
            return w.truth(w.menu[[i]])[0]+w.noise[i]

        start = perf_counter()
        p = explore(initial, w.menu, Source("probes"), read, policy=policy, seed=seed+3)
        assert tuple(seen) == p.indices and len(seen) == 12
        clocks[policy] += perf_counter()-start
        plans[policy] = p

    # No held-out response has been generated until all requests have closed.
    core = w.witness(1, False)
    ring = w.witness(w.limit, True) if w.limit > 1 else ()
    audits = tuple((b.inputs, b.outputs) for b in core)
    decisions = {}
    for method in POLICIES:
        start = perf_counter()
        if method in plans:
            decisions[method] = plans[method].verify(core, ring)
        else:
            decisions[method] = Language().study(Source(method), training[method], audits)
        clocks[method] += perf_counter()-start

    test = w.test()
    results = {}
    for method, d in decisions.items():
        if method in plans:
            p = plans[method]
            raw = p.candidate.predict(test[1][0])
            forecasts = [d.read(x, units=initial.units, mode=initial.mode)[0] for x, y in test]
            head = (len(p.indices), p.tested, len(p.surprises))
            tail = (p.candidate.power, any(r.name == "extension" for r in d.regions))
        else:
            valid = d.status == "conditional"
            forecasts = [Language().predict(d, x) if valid else np.full(len(x), np.nan) for x, y in test]
            raw = forecasts[1] if valid else None
            head = (0 if method == "original" else 12, d.tested, 0)
            tail = (d.status, valid)
        metrics = sum((scores(f, pair[1]) for f, pair in zip(forecasts, test)), ())
        raw_error = float(rms(raw-test[1][1])) if raw is not None else None
        results[method] = (*head, *metrics, raw_error, *tail)
    return results


def aggregate(rows):
    summary = {}
    for method in POLICIES:
        items = [dict(zip(FIELDS, r[method])) for r in rows]

        def mean(key):
            values = [r[key] for r in items if r[key] is not None]
            return float(np.mean(values)) if values else None
        result = {k: mean(k) for k in FIELDS[3:10]}
        result.update(queries=sum(r["queries"] for r in items),
                      tested=sum(r["tested"] for r in items),
                      detected=sum(r["surprises"] > 0 for r in items),
                      extended=sum(r["extended"] for r in items),
                      failed=sum((r["outer_rms"] or 0.) > FIT for r in items),
                      empty=sum(r["outer_rms"] is None for r in items))
        summary[method] = result
    return summary


def run():
    clocks = dict.fromkeys(POLICIES, 0.)
    rows = {kind: [trial(seed, kind, clocks) for seed in range(12000, 12020)] for kind in CASES}
    summary = {k: aggregate(v) for k, v in rows.items()}
    summary["accessible"] = aggregate(sum((rows[k] for k in CASES[:-1]), []))
    return dict(fields=FIELDS, summary=summary, paired=rows, seconds=clocks)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
