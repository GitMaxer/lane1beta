"""All placements of two bad contacts, with a stricter mixing metric."""
from collections import Counter
from itertools import combinations
import json
import numpy as np
from hkb import investigate_mechanism
from .world import World, LAWS

METHODS = ("cyclic", "five", "adaptive")


def trial(seed, fault, contacts):
    w = World(seed, fault=fault, switch=True, contacts=contacts)
    outcomes = {}
    for method in METHODS:
        d = investigate_mechanism(w.rig, w.read, seed=seed, routing=method)
        model, error = d.accepted, None
        outcome = "abstain"
        graph = bool(model and model.structure == w.truth and set(model.axes) == set(w.axes))
        if model:
            if set(model.axes) == set(w.axes):
                matched = [model.mixing[model.axes.index(k)] for k in w.axes]
                error = float(np.max(abs(w.mix-matched)))
            outcome = "exact" if graph and error <= .01 else "wrong"
        outcomes[method] = dict(outcome=outcome, graph=graph, error=error,
                                status=d.status, exposures=d.exposures, conflicts=d.conflicts)
    return dict(seed=seed, contacts=contacts, results=outcomes)


def run():
    data, summary = {}, {}
    for name in ("clean", "double", "upstream"):
        slots = list(combinations(range(len(LAWS)), 2)) if name == "double" else [(0, 1)]
        rows = [trial(seed, None if name == "clean" else name, pair)
                for seed in range(9400, 9405) for pair in slots]
        data[name], summary[name] = rows, {}
        for method in METHODS:
            results = [r["results"][method] for r in rows]
            summary[name][method] = dict(
                outcomes=dict(Counter(r["outcome"] for r in results)),
                graph=sum(r["graph"] for r in results),
                cost=sum(r["exposures"] for r in results),
                max_error=max((r["error"] for r in results if r["error"] is not None), default=None))
    return dict(summary=summary, paired=data)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
