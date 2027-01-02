"""Chronological replication of alternative decisions at the first disagreement."""
import json
import numpy as np
from .drift import KINDS, STEPS, start, block

RULES = ("frozen", "immediate", "confirm", "hedge")


def trial(w, initial, kind):
    state = initial
    rows = []
    for step in range(STEPS):
        offer = block(w, step, kind, False)[0].sample
        state = state.observe(step, offer.inputs, offer.source, offer.outputs.__getitem__)
        factors = {p: state.factor(p) for p in RULES}
        test, changed = block(w, step, kind, True)
        forecasts = {p: state.scenario(test, p) for p in RULES}
        errors = {p: abs(test.sample.outputs-y) for p, y in forecasts.items()}
        old = errors["frozen"] <= w.parent.chart.tolerance
        results = {p: dict(mse=float(np.mean(e**2)), factor=factors[p],
                           lost=int(sum(old & (e > w.parent.chart.tolerance))),
                           gained=int(sum(~old & (e <= w.parent.chart.tolerance))))
                   for p, e in errors.items()}
        rows.append(dict(step=step, changed=changed, status=state.windows[-1].status,
                         indices=state.windows[-1].indices, results=results))
    return dict(seed=w.seed, steps=rows), state.key


def stats(records):
    out = {}
    for p in RULES:
        rows = [r["results"][p] for item in records for r in item["steps"]]
        out[p] = dict(rms=float(np.sqrt(np.mean([r["mse"] for r in rows]))),
                      lost=sum(r["lost"] for r in rows), gained=sum(r["gained"] for r in rows))
    return out


def run():
    paired = {k: [] for k in KINDS+("brief",)}
    for seed in range(15400, 15412):
        w, initial = start(seed)
        keys = {}
        for k in paired:
            row, keys[k] = trial(w, initial, k)
            paired[k].append(row)
        if keys["brief"] != keys["transient"] or keys["stable"] != keys["after_last"]:
            raise ValueError("the monitor has access to a hidden observation")
    return dict(summary=stats(sum(paired.values(), [])), paired=paired,
                by_case={k: stats(rows) for k, rows in paired.items()})


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
