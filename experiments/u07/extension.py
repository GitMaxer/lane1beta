"""Fresh wide-range paired trials. No reuse of the failed stress panels."""
import json
import numpy as np
from hkb.discovery import discover
from hkb.panels import Panel
from .formulas import LAW, support
from .samples import cases
from .stress import simulate


def trial(kind, degree, seed):
    axis, data = simulate(kind, seed, wide=True)
    truth = tuple(((axis, p),) for p in range(1, degree+1))

    def panel(part, **kwargs):
        return Panel(LAW, cases((LAW,), f"{kind}.{seed}.{part}", data[part], **kwargs))

    train = panel("train")
    proposals = {m: discover(train, mode=m).choose() for m in ("sparse", "hierarchy")}
    a, b = panel("a"), panel("b")
    decisions = {m: choice.audit(a, b) for m, choice in proposals.items()}
    test = panel("test", hide="P")
    predictions = {m: d.predict(test) for m, d in decisions.items()}
    rows = {}
    for m, d in decisions.items():
        structure = support(d.revision.operator) if d.revision else None
        rows[m] = dict(admitted=bool(d.revision), exact=structure == truth,
                       mae=float(np.mean(abs(predictions[m]-data["test"]["P"][1])/test.base)))
    return rows


def run():
    paired, summary = {}, {}
    for k, degree in (("linear", 1), ("cubic", 3), ("quartic", 4), ("unseen", 0)):
        paired[k] = [trial(k, degree, seed) for seed in range(7400, 7420)]
        summary[k] = {}
        for m in ("sparse", "hierarchy"):
            rows = [r[m] for r in paired[k]]
            summary[k][m] = dict(admitted=sum(r["admitted"] for r in rows),
                                 exact=sum(r["exact"] for r in rows),
                                 mae=float(np.mean([r["mae"] for r in rows])))
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
