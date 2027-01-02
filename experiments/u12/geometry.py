"""Holes, unfamiliar combinations and argument substitution."""
import json
import numpy as np
from hkb.validity import Chart, Sample, Restriction, intersection
from hkb.witness import Source, Unresolved


def trial(seed, kind):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (512, 2))
    if kind == "hole":
        x = x[np.max(abs(x), axis=1) > .42]
        gap = rng.uniform(-.17, .17, (128, 2))
    else:
        x[:, 1] = x[:, 0]+rng.uniform(-.035, .035, len(x))
        gap = rng.uniform(.45, .85, (128, 2))*[1., -1.]
    y = x.sum(axis=1)
    y[np.argmin(np.sum((x-[.72, .72])**2, axis=1))] += .2
    data = Sample.read(Source("trace"), x, y)
    chart = Chart.fit("sum", (data,), lambda u: u.sum(axis=1), .003)

    def query(z):
        return chart.inspect(z, units=data.units, mode=data.mode)

    box = np.all((gap >= x.min(0)) & (gap <= x.max(0)), axis=1)
    near = x[:128]+rng.normal(0., .002, (128, 2))
    inside = query(near).accepted
    # The second branch transforms familiar input into an unsupported argument.
    composed = intersection(near, (Restriction(chart, data.units, lambda u: u),
                                   Restriction(chart, data.units, lambda u: u+3)), mode=data.mode)
    blocked = 0
    for units, mode, withdrawn in ((("m", "1"), "lab", ()), (data.units, "other", ()),
                                   (data.units, "lab", ("trace",))):
        try:
            chart.inspect(near, units=units, mode=mode, withdrawn=withdrawn)
        except Unresolved:
            blocked += 1
    return dict(box=int(box.sum()), gap=int(query(gap).accepted.sum()), near=int(inside.sum()),
                composed=int(composed.sum()), exceptions=len(chart.counterexamples), blocked=blocked)


def run():
    paired = {k: [trial(seed, k) for seed in range(12100, 12120)] for k in ("hole", "joint")}
    return dict(paired=paired, summary={k: {m: sum(r[m] for r in batch) for m in batch[0]}
                                        for k, batch in paired.items()})


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
