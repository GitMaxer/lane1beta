"""Score the fixed second set of decisions, retaining pre-detection errors."""
from hashlib import sha256
import json
import numpy as np
from hkb.experimental import locations
from hkb.temporal import rms
from ..verify import check
from .timing import run as forecast, changes, SCENARIOS, POLICIES
from .study import ROOT, interval, save
from .worlds import Lab

PIN = "33232225ed191ec3e7635f2cae5abf82357961b523bbac532090795f2bd7e153"


def run():
    data = (ROOT/"timing_forecasts.json").read_bytes()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != PIN:
        raise ValueError("unexpected forecast file")
    frozen = json.loads(data)
    check(json.loads(json.dumps(forecast(), allow_nan=False)), frozen, "timing")
    rows = []
    for block in frozen["blocks"]:
        seed = block["seed"]
        lab = Lab(seed)
        if list(map(list, locations(lab.future))) != block["trajectory"]:
            raise ValueError("unexpected test")
        for case in SCENARIOS:
            actual = []
            for t, row in enumerate(lab.future):
                action, delta = changes(lab, case, t)
                actual.append(float(lab.goal((row,), **action)[0]+delta))
            scores = {}
            for policy in POLICIES:
                plan = block["cases"][case][policy]
                error = np.array(plan["prediction"])-actual
                misses = np.flatnonzero(abs(error) > .03).tolist()
                unsupported = sum(c["decision"] is None for c in plan["checks"])
                scores[policy] = dict(success=bool(plan["checks"]) and not unsupported
                                      and rms(error) <= .03, rms=rms(error), misses=misses,
                                      unsupported=unsupported, cost=plan["count"])
            rows.append(dict(seed=seed, case=case, observed=actual, methods=scores))
    summary = {}
    for case in SCENARIOS:
        summary[case] = {}
        for policy in POLICIES:
            selected = [r["methods"][policy] for r in rows if r["case"] == case]
            summary[case][policy] = dict(rms=rms([e["rms"] for e in selected]),
                misses=sum(len(e["misses"]) for e in selected),
                **{k: sum(e[k] for e in selected) for k in ("success", "unsupported", "cost")})
    delta = interval([np.mean([int(r["methods"]["adaptive"]["success"])
                               -int(r["methods"]["live"]["success"])
                               for r in rows if r["seed"] == seed]) for seed in range(17500, 17516)])
    return dict(paired=rows, summary=summary, delta=delta, pin=PIN)


if __name__ == "__main__":
    save("timing_score", run())
