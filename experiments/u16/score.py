"""Score numbers frozen in the preceding commit. No refit on the test."""
from hashlib import sha256
import json
import numpy as np
from hkb.temporal import rms
from hkb.theory_book import crossing
from ..verify import check
from .joint import METHODS, CASES, create, run as forecast
from .frontier import report
from .study import ROOT, save

PIN = "cef2d4df085ef582bd8ba8887124716715b04c6a5c3b1ca9de8b11b38d88b6ca"


def evaluate(decision, hidden):
    values = decision["predictions"]
    issued = decision["status"] == "issued"
    if len(values) != (len(hidden) if issued else 0):
        raise ValueError("incomplete prediction")
    error = rms(np.array(hidden)-(values or 0.))
    predicted, actual = crossing(values), crossing(hidden)
    hit = actual is not None and predicted is not None and abs(actual-predicted) <= 1
    return dict(state=decision["status"], issued=issued, success=issued and error <= .03,
                rms=error, event=actual, predicted=predicted, hit=hit, probes=decision["probes"])


def run():
    data = (ROOT/"sealed.json").read_bytes()
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != PIN:
        raise ValueError("the archived predictions changed")
    sealed = json.loads(data)
    check(forecast(), sealed, "frozen decisions")
    rows = []
    for row in sealed["paired"]:
        case, seed = row["case"], row["seed"]
        test = create(seed, case).reveal()
        if list(map(list, test.inputs)) != row["rows"]:
            raise ValueError("wrong trajectory")
        scores = {k: evaluate(row["runs"][k], test.outputs) for k in METHODS}
        rows.append(dict(seed=seed, case=case, runs=scores, observed=test.outputs))
    return dict(report(rows, METHODS, CASES), sealed=PIN, readings_per_method=560*len(rows))


if __name__ == "__main__":
    save("joint", run())
