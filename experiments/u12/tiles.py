"""One fixed allocation of witness measurements, two ways to audit it."""
import json
from time import perf_counter
import numpy as np
from hkb.language import Language
from hkb.refutation import explore, tiles
from hkb.theories import FIT
from hkb.witness import Source
from .frontier import World, CASES, scores


def panel(w, name):
    pieces = []
    for i, a in enumerate((-2, -1, 0, 1)):
        for j, b in enumerate((-2, -1, 0, 1)):
            if i in (0, 3) or j in (0, 3):
                pieces.append(w.rng.uniform(0., 1., (12, 2)) + (a, b))
    return w.sample(name, np.concatenate(pieces))


def trial(seed, kind):
    w = World(seed, kind)
    initial = w.opening
    near = w.sample("near", w.positions(12, 1))

    def read(i):
        return w.truth(w.menu[[i]])[0]+w.noise[i]

    p = explore(initial, w.menu, Source("probes"), read)
    # The assignment function and formula are fixed before taking measurements.
    core = w.witness(1, False)
    ring = panel(w, "a"), panel(w, "b")
    assert set(tiles(initial, ring[0].inputs)) == set(range(16))-{5, 6, 9, 10}
    whole = p.verify(core, ring)
    split = p.verify(core, ring, partition=True)
    ref = Language().study(Source("eleven"), (initial.inputs+near.inputs, initial.outputs+near.outputs),
                           tuple((b.inputs, b.outputs) for b in core))
    outcomes = {}
    for region, (x, y) in enumerate(w.test()):
        for m, d in (("eleven", ref), ("whole", whole), ("split", split)):
            pred = (Language().predict(d, x) if m == "eleven"
                    else d.read(x, units=initial.units, mode=initial.mode)[0])
            outcomes.setdefault(m, []).extend(scores(pred, y))
    return dict(results=outcomes, tested=[ref.tested, p.tested], queries=len(p.indices),
                approved=next((r.approved for r in split.regions if r.name == "extension"), ()))


def summarize(rows):
    out = {}
    for m in ("eleven", "whole", "split"):
        values = [r["results"][m] for r in rows]
        fields = ("center_coverage", "center_false", "center_rms", "outer_coverage", "outer_false",
                  "outer_rms")
        out[m] = {k: (float(np.mean(z)) if (z := [a for a in v if a is not None]) else None)
                  for k, v in zip(fields, zip(*values))}
        out[m]["failed"] = sum((v[-1] or 0.) > FIT for v in values)
        out[m]["empty"] = sum(v[-1] is None for v in values)
    return out


def run():
    start = perf_counter()
    rows = {k: [trial(seed, k) for seed in range(12400, 12420)] for k in CASES[:-1]}
    summary = {k: summarize(v) for k, v in rows.items()}
    summary["accessible"] = summarize(sum(rows.values(), []))
    return dict(summary=summary, paired=rows, seconds=perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
