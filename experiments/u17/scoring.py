"""Reproduce the decisions and score only the previously published vectors."""
from hashlib import sha256
import json
import numpy as np
from hkb.experimental import locations
from hkb.temporal import rms
from ..verify import check
from .prospective import run as forecast, CASES, METHODS, regime
from .study import ROOT, interval, save
from .worlds import Lab

PIN = "4dd5912cdf15dba13c96290a77d8467836f3f17f7de14a44feefa66df4cead48"


def reveal(lab, case):
    answers = []
    for index, row in enumerate(lab.future):
        changes, bias = regime(lab, case, index//8)
        if case == "after" and index >= 28:
            changes = {"reverse": lab.seed % 3}
        answers.append(float(lab.goal((row,), **changes)[0]+bias))
    return answers


def run():
    data = (ROOT/"forecasts.json").read_bytes()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != PIN:
        raise ValueError("unexpected forecast file")
    frozen = json.loads(data)
    check(json.loads(json.dumps(forecast(), allow_nan=False)), frozen, "historical decisions")
    rows = []
    for block in frozen["blocks"]:
        seed = block["seed"]
        lab = Lab(seed)
        if list(map(list, locations(lab.future))) != block["trajectory"]:
            raise ValueError("trajectory changed")
        for case in CASES:
            actual = reveal(lab, case)
            methods = {}
            for name in METHODS:
                record = block["cases"][case][name]
                error = np.asarray(record["prediction"])-actual
                flags = abs(error) > .03
                choices = record["choices"]
                missed = choices.count(None)
                methods[name] = dict(rms=rms(error), misses=int(flags.sum()),
                    success=not missed and rms(error) <= .03, unsupported=missed,
                    by_block=flags.reshape(4, 8).sum(axis=1).tolist(),
                    false_changes=sum(c not in (None, "base") and not regime(lab, case, i)[0]
                                      and case != "outside" for i, c in enumerate(choices)))
            rows.append(dict(seed=seed, case=case, observed=actual, methods=methods))
    summary = {}
    for case in CASES:
        summary[case] = {}
        for method in METHODS:
            logs = [r["methods"][method] for r in rows if r["case"] == case]
            summary[case][method] = dict(rms=rms([e["rms"] for e in logs]),
                **{k: sum(e[k] for e in logs) for k in ("success", "misses", "unsupported",
                                                       "false_changes")})
    delta = interval([np.mean([int(r["methods"]["live"]["success"])
                               -int(r["methods"]["before"]["success"])
                               for r in rows if r["seed"] == seed]) for seed in range(17300, 17316)])
    return dict(paired=rows, summary=summary, delta=delta, pin=PIN)


if __name__ == "__main__":
    save("scoring", run())
