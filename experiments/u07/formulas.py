"""Paired synthetic worlds. Only this simulator and scorer know the supports."""
from dataclasses import replace
import json
import numpy as np
from hkb.discovery import discover
from hkb.panels import Panel
from ..u06.gas import LAW as IDEAL, R
from .samples import cases

LAW = replace(IDEAL, conditions=(), name="pressure in gas samples")
AXES = tuple("x"+str(i) for i in range(6))
SOLVABLE = ("simple", "inverse", "interaction", "compound", "alias")
CONTROLS = ("twins", "shift", "unseen", "null")
METHODS = ("base", "factor", "affine", "passive", "random", "active", "collisions")


def simulate(kind, seed):
    rng = np.random.default_rng(seed)
    i, j, k = rng.permutation(6)[:3]
    x, y, z = (AXES[a] for a in (i, j, k))
    single = ((x, 1),)
    truth = {"simple": (single,), "inverse": (((x, -1),),),
             "interaction": (tuple(sorted(((x, 1), (y, 1)))),),
             "compound": tuple(sorted((((x, 2),), tuple(sorted(((y, 1), (z, -1))))))),
             "alias": (single,)}.get(kind)
    panels = {}
    for part, n in (("train", 64), ("pool", 24), ("a", 32), ("b", 32), ("test", 64)):
        width = .5 if part == "test" else .4
        sensors = rng.uniform(1-width, 1+width, (6, n))
        a, b, c = sensors[[i, j, k]]
        if kind in ("alias", "twins") and part in ("train", "pool"):
            sensors[j] = a
            if kind == "alias" and part == "pool":
                probes = rng.choice(n, 3, replace=False)
                sensors[j, probes] = np.where(a[probes] <= 1, 1.38, .62)
        ratios = {"simple": a, "inverse": 1+.22/a, "interaction": 1+.18*a*b,
                  "compound": 1+.15*a**2-.10*b/c, "alias": 1+.24*a,
                  "twins": 1+.24*a, "shift": 1+(-.24 if part in ("b", "test") else .24)*a,
                  "unseen": 1+.24*rng.uniform(.6, 1.4, n), "null": np.ones(n)}
        amount = rng.uniform(.7, 1.3, n)
        temperature = rng.uniform(240, 450, n)
        volume = rng.uniform(.015, .040, n)
        base = R * amount*temperature/volume
        noise = rng.normal(0., .003, n)
        if part == "train":
            noise[rng.choice(n, 3, replace=False)] += [.13, -.09, .11]
        zero = np.zeros(n)
        panels[part] = {"n": ("mol", amount, zero), "T": ("K", temperature, zero),
                        "V": ("m3", volume, zero),
                        **{role: ("1", value, zero) for role, value in zip(AXES, sensors)},
                        "P": ("Pa", base*(ratios[kind]+noise), .003*base)}
    return truth, panels


def support(op):
    return tuple(sorted(tuple((k, p) for k, _, p in part.terms) for part in op.components))


def trial(kind, seed, *, trace=False):
    truth, data = simulate(kind, seed)

    def read(part, **kwargs):
        return cases((LAW,), f"{kind}.{seed}.{part}", data[part], **kwargs)

    train, journal = Panel.capture(LAW, read("train"))
    assert sum(train.collisions) == len(journal.for_law(LAW))
    pool = Panel(LAW, read("pool", hide="P"))
    fitted = {mode: discover(train, mode=mode) for mode in ("factor", "affine", "sparse")}
    fitted["collisions"] = discover(train, collisions_only=True)
    choices = {}
    for method in METHODS[1:]:
        policy = method if method in ("random", "active") else (
            "active" if method == "collisions" else "passive")
        queries = []

        def reveal(i):
            assert i not in queries
            queries.append(i)
            return read("pool", indices=(i,))[0]

        choice = fitted.get(method, fitted["sparse"]).choose(pool, reveal, policy=policy, seed=seed+93)
        assert tuple(queries) == tuple(i for i, key in choice.answers)
        choices[method] = choice
    a, b = (Panel(LAW, read(part)) for part in ("a", "b"))
    decisions = {k: v.audit(a, b) for k, v in choices.items()}
    test = Panel(LAW, read("test", hide="P"))
    predictions = {"base": np.array(test.base)}
    predictions.update({k: d.predict(test) for k, d in decisions.items()})
    target = data["test"]["P"][1]
    result = {}
    for method, pred in predictions.items():
        d = decisions.get(method)
        revision = d.revision if d else None
        state = ("base" if not d else "admit" if revision else
                 "rejected" if d.checks else d.choice.status)
        exact = bool(revision and support(revision.operator) == truth)
        err = float(np.mean(abs(pred-target)/test.base))
        result[method] = (state, exact, len(d.choice.answers) if d else 0, err)
    if not trace:
        return result
    d = decisions["active"]
    return dict(seed=seed, world=kind, collisions=sum(train.collisions),
                controls=len(train.points)-sum(train.collisions),
                fits=fitted["sparse"].evaluated, near_ties=len(fitted["sparse"].alternatives),
                questions=[i for i, _ in d.choice.answers], truth=truth,
                support=support(d.choice.proposal.operator) if d.choice.proposal else None,
                coefficients=([d.choice.proposal.operator.intercept,
                               *(p.coefficient for p in sorted(d.choice.proposal.operator.components,
                                                               key=lambda c: c.terms))]
                              if d.choice.proposal else []),
                checks=[vars(c) for c in d.checks], outcomes=result)


def summary(rows):
    states, correct, costs, errors = zip(*rows)
    return dict(admitted=states.count("admit"), exact=sum(correct), ambiguous=states.count("ambiguous"),
                rejected=states.count("rejected"), insufficient=states.count("insufficient"),
                queries=sum(costs), mae=float(np.mean(errors)))


def run():
    rows = {kind: [trial(kind, seed) for seed in range(7100, 7112)] for kind in SOLVABLE+CONTROLS}
    groups = {**{k: (k,) for k in rows}, "solvable": SOLVABLE, "controls": CONTROLS}
    totals = {name: {m: summary([r[m] for k in kinds for r in rows[k]]) for m in METHODS}
              for name, kinds in groups.items()}
    return dict(summary=totals, paired={kind: {m: [round(r[m][3], 10) for r in trials]
                                               for m in METHODS} for kind, trials in rows.items()},
                states={kind: {m: [r[m][:3] for r in trials] for m in METHODS}
                        for kind, trials in rows.items()})


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
