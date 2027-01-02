"""Independent calibration, exception search, two audits, locked terminal forecasts."""
from dataclasses import asdict, replace
from collections import Counter
import json
import numpy as np
from hkb.core import digest
from hkb.witness import Source, Unresolved
from goa.discovery import Block, Case, forecast, investigate
from goa.topology import Track, discover

KINDS = ("phase", "lift", "variable", "regime", "curvature", "mixed", "fault", "shift")
TOL = 1.


def tracks(seed, periods, suffix, *, short=False, coupled=False):
    rng = np.random.default_rng(seed)
    t = np.arange(240)
    axes = []
    for i, p in enumerate(periods):
        v = (0.25 if short else rng.uniform(8., 13.))
        x = rng.uniform(20, 50) + t*v + 5*np.sin(t*.12+i)
        if i and not coupled:
            x += 32*np.sin(t*.085)
        if i and coupled:
            x = raw
        raw = x
        axes.append((x + rng.normal(0., .004, len(t))) % p if p else x)
    return Track(Source(suffix), suffix, tuple(map(tuple, np.array(axes).T.tolist())))


def topology(seed, periods, **options):
    return discover(*(tracks(seed+i, periods, str(seed+i), **options) for i in range(2)), step=18.)


def cases(seed, p, count, label, gaps=False):
    rng = np.random.default_rng(seed)
    for i in range(count):
        n = int(rng.integers(30, 95))
        velocity = rng.uniform(6., 14., n)*rng.choice([-1, 1])
        if i % 3 == 0:
            velocity[int(.65*n):] *= -1
        winding = np.r_[0., np.cumsum(velocity)]
        actual = rng.uniform(0., p) + winding
        trace = ((actual + rng.normal(0., .015, n+1)) % p).tolist()
        if gaps:
            trace[1:21] = [None]*20
        case = Case(f"{label}.{i}", tuple(trace), float(rng.uniform(-2, 2)), i % 2)
        yield case, float(winding[-1])


def make(seed, p, kind, block, count=20, gaps=False):
    source = f"{seed}/{kind}/{block}"
    rng = np.random.default_rng(seed+70000+block)
    rows, outputs = [], []
    for case, d in cases(seed*100+block, p, count, source, gaps):
        phase = (d + p/2) % p - p/2
        y = dict(phase=phase, lift=d, variable=d+7*case.load,
                 regime=d+16*case.mode, curvature=d+.09*d*abs(d)/p,
                 mixed=phase+7*case.load,
                 fault=d+float(rng.choice([-18., 18.])),
                 shift=d+(7 if block < 3 else -7)*case.load)[kind]
        rows.append(case)
        outputs.append(float(y+rng.normal(0., .02)))
    return Block(Source(source), tuple(rows), tuple(outputs))


def trial(seed, kind):
    p = float([240, 300, 360][seed % 3])
    chart = topology(2*seed, (p,))
    opening, a, b = [make(seed, p, kind, i) for i in range(3)]
    study = investigate(chart, opening, tolerance=TOL).verify(a).verify(b)
    test = make(seed, p, kind, 3, 32)
    # Forecasting consumes inputs only. Even failed candidates get a diagnostic
    # prediction for scoring, never a deployment permit.
    future = forecast(study.model, test.cases)
    pin = digest(asdict(future))
    result = study.credit(opening, test, future)
    errors = future.errors(test)
    n = len(errors)
    right = sum(v <= TOL for v in errors) if study.admitted else 0
    return dict(seed=seed, kind=kind, period=float(chart.periods[0]),
                model=asdict(study.model), approved=study.admitted, pin=pin,
                answers=n if study.admitted else 0, right=right,
                hidden=n, false_admission=bool(study.admitted and right < n), **result)


def controls(seed):
    p = float([240, 300, 360][seed % 3])
    chart = topology(2*seed, (p,))
    results = []
    for goal in ("phase", "lift"):
        study = investigate(chart, make(seed, p, goal, 0), tolerance=TOL)
        study = study.verify(make(seed, p, goal, 1)).verify(make(seed, p, goal, 2))
        for gap in (False, True):
            held = make(seed, p, goal, 4+int(gap), 32, gap)
            study.origin.separate(held.origin)
            for name in ("raw", "phase", "adaptive"):
                model = replace(study.model, route=name) if name != "adaptive" else study.model
                pred = (forecast(model, held.cases) if name != "adaptive"
                        else study.issue(held.cases))
                # With a long gap, no amount of luck qualifies a winding estimate.
                unknown = goal == "lift" and gap
                issued = sum(v is not None for v in pred.predictions)
                correct = 0 if unknown else sum(e <= TOL for e in pred.errors(held))
                results.append((goal, gap, name, correct, issued-correct, 32-issued))
    return results


def run():
    report, groups, records = {}, {}, []
    for kind in KINDS:
        group = [trial(i, kind) for i in range(24000, 24012)]
        records.extend(group)
        groups[kind] = {k: sum(int(row[k]) for row in group) for k in (
            "approved", "false_admission", "answers", "right", "hidden",
            "total", "geometry", "law", "both", "union")}
    shapes = Counter()
    for i in range(24030, 24042):
        for label, ps, opts in (("line", (None,), {}), ("phase", (340.,), {}),
                                ("two", (330., 280.), {}), ("arc", (360.,), dict(short=True)),
                                ("coupled", (310., 310.), dict(coupled=True))):
            try:
                shape = topology(2*i, ps, **opts)
                shapes[f"{label}/{shape.geometry}/{shape.dimension}"] += 1
            except Unresolved:
                shapes[f"{label}/unknown"] += 1
        for goal, gap, name, right, wrong, unknown in controls(i):
            row = report.setdefault(f"{goal}/{'gap' if gap else 'full'}/{name}", [0, 0, 0])
            for j, number in enumerate([right, wrong, unknown]):
                row[j] += number
    total = {k: sum(g[k] for g in groups.values()) for k in groups["phase"]}
    if total["union"] != total["geometry"] + total["law"] - total["both"]:
        raise AssertionError("double counting")
    return dict(topology=dict(shapes), drum=report, by_kind=groups, totals=total, records=records)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
