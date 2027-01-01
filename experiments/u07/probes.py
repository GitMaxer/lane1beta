"""Fresh-data comparison of equal-cost discovery plans before final freezing."""
import json
import numpy as np
from hkb.discovery import discover
from hkb.panels import Panel
from ..u06.gas import R
from .formulas import LAW, AXES, support
from .samples import cases
from .stress import simulate


def instruments(seed):
    rng = np.random.default_rng(10*seed)
    x = rng.uniform(.35, 1.65, (6, 128))
    zero = np.zeros(128)
    return {"n": ("mol", rng.uniform(.7, 1.3, 128), zero),
            "T": ("K", rng.uniform(240, 450, 128), zero),
            "V": ("m3", rng.uniform(.015, .040, 128), zero),
            **{name: ("1", values, zero) for name, values in zip(AXES, x)}}


def measure(inputs, indices, kind, axis, seed):
    data = {k: (u, v[list(indices)], s[list(indices)]) for k, (u, v, s) in inputs.items()}
    base = R*data["n"][1]*data["T"][1]/data["V"][1]
    x = data[axis][1]
    rng = np.random.default_rng(10*seed+1)
    noise = rng.normal(0., .003, 128)[list(indices)]
    if kind == "unseen":
        x = rng.uniform(.35, 1.65, 128)[list(indices)]
    y = 1+.23*x
    if kind == "cubic":
        y += .18*(x-1)**3
    elif kind == "quartic":
        y += .65*(x-1)**4
    data["P"] = ("Pa", base*(y+noise), .003*base)
    return data


def trial(kind, degree, seed):
    axis, data = simulate(kind, seed, wide=True)
    truth = tuple(((axis, p),) for p in range(1, degree+1))
    prefix = f"{kind}.{seed}."
    opening = cases((LAW,), prefix+"train", data["train"])
    search = discover(Panel(LAW, opening), mode="hierarchy")
    inputs = instruments(seed)
    # Construct the masked map without computing a single candidate response.
    pool = Panel(LAW, cases((LAW,), prefix+"pool",
                            {**inputs, "P": ("Pa", None, None)}, hide="P"))
    random = tuple(map(int, np.random.default_rng(seed).choice(128, 24, replace=False)))
    directed = search.plan(pool, 24, seed=seed)
    proposals = {"original": search.choose()}
    for m, ix in (("random", random), ("directed", directed)):
        extra = measure(inputs, ix, kind, axis, seed)
        selected = cases((LAW,), prefix+"pool", extra, labels=ix)
        rows = Panel(LAW, selected)
        assert tuple(p.inputs for p in rows.points) == tuple(pool.points[i].inputs for i in ix)
        proposals[m] = discover(Panel(LAW, opening+selected), mode="hierarchy").choose()
    a, b = (Panel(LAW, cases((LAW,), prefix+p, data[p])) for p in ("a", "b"))
    decisions = {m: f.audit(a, b) for m, f in proposals.items()}
    test = Panel(LAW, cases((LAW,), prefix+"test", data["test"], hide="P"))
    predictions = {m: d.predict(test) for m, d in decisions.items()}
    results = {}
    for m, d in decisions.items():
        structure = support(d.revision.operator) if d.revision else None
        results[m] = dict(admitted=bool(d.revision), exact=structure == truth,
                          mae=float(np.mean(abs(predictions[m]-data["test"]["P"][1])/test.base)))
    return results, len(search.rivals)


def run():
    paired, summary = {}, {}
    for kind, degree in (("linear", 1), ("cubic", 3), ("quartic", 4), ("unseen", 0)):
        rows = [trial(kind, degree, seed) for seed in range(7500, 7520)]
        paired[kind] = rows
        summary[kind] = {"competitive": sum(n >= 2 for _, n in rows)}
        for m in ("original", "random", "directed"):
            batch = [r[m] for r, _ in rows]
            summary[kind][m] = dict(admitted=sum(r["admitted"] for r in batch),
                                    exact=sum(r["exact"] for r in batch),
                                    mae=float(np.mean([r["mae"] for r in batch])))
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
