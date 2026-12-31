"""Separate cost, extrapolation and falsification experiments on unseen seeds."""
import json
from time import perf_counter_ns

import numpy as np

from .contract import Query
from .isometry import fit
from .readplan import ReadPlan
from .superposition import address
from .transport_world import World, PATHS, TRAIN, prediction, samples

SEEDS = (11003, 11027, 11047)


def audit(seed, width):
    w = World(seed, held=12, noise=.15)
    m = w.acquire(width)
    q = w.queries[0]
    start = perf_counter_ns()
    plan = ReadPlan.compile(m.memory, address(Query.parse(q)))
    build = (perf_counter_ns()-start)/1e6
    elapsed = {"full": [], "plan": []}
    worst = 0.
    for i, path in enumerate(PATHS * 4):
        for name in (("plan", "full") if i % 2 else ("full", "plan")):
            before = perf_counter_ns()
            answer = m.read(q, tuple(path), plan=plan if name == "plan" else None)
            elapsed[name].append((perf_counter_ns()-before)/1e6)
            worst = max(worst, float(np.linalg.norm(prediction(answer)-w.truth(w.inputs[0], path))))
    assert worst < 1e-7
    assert m.read(w.queries[1], ("a",), plan=plan).status == "wrong_address"
    rng = np.random.default_rng(seed)
    x = np.pad(w.rows["a"], ((0, 0), (0, width-12)))
    y = np.pad(w.rows["a"] @ w.maps["a"], ((0, 0), (0, width-12)))
    results = {}
    for rate in (0., .15, .30, .50, 1., "jitter"):
        corrupted = y.copy()
        if rate == "jitter":
            corrupted[:TRAIN, :12] += samples(rng, TRAIN, 1e-4)
        else:
            ids = rng.choice(TRAIN, round(TRAIN*rate), replace=False)
            corrupted[ids] = y[np.roll(ids, 1)]
        try:
            op = fit(x[:TRAIN], corrupted[:TRAIN], x[TRAIN:], y[TRAIN:])
        except ValueError as exc:
            results[str(rate)] = dict(status=str(exc))
            continue
        tests = samples(rng, 32, .12)
        expected = tests @ w.maps["a"]
        got = np.array([op.apply(z) for z in np.pad(tests, ((0, 0), (0, width-12)))])
        errors = np.linalg.norm(got[:, :12]-expected, axis=1)
        results[str(rate)] = dict(status="admitted", retained=op.retained,
                                  correct=int(np.sum(errors < 1e-7)), worst=float(errors.max()))
    return dict(seed=seed, width=width, ms={k: float(np.median(v)) for k, v in elapsed.items()},
                plan_ms=build, bytes=plan.nbytes(), worst=worst, estimator=results)


if __name__ == "__main__":
    print(json.dumps([audit(s, n) for s in SEEDS for n in (256, 512)], indent=2, allow_nan=False))
