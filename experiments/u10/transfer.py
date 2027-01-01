"""Transfer the operator without trusting the original binding or coefficients."""
import json
import numpy as np
from hkb import TemporalMemory
from .lab import Lab


def trial(seed, kind):
    w = Lab(seed, kind)
    first = TemporalMemory().learn(w.schedule, w.read, seed=seed)
    next_lab = Lab(seed, kind, release=1)
    next_lab.slope *= .83
    next_lab.weight *= -1.14
    cold = TemporalMemory().learn(next_lab.schedule, next_lab.read, seed=seed)
    warm = first.learn(next_lab.schedule, next_lab.read, seed=seed, transfer=True)
    source = w.rig.sources[0].name
    held = warm.without(source)
    x, y = next_lab.hidden()
    row = dict(seed=seed, withdrawn=held.resolve(next_lab.rig) is None)
    for name, memory in (("cold", cold), ("warm", warm)):
        d = memory.history[-1]
        forecast = d.forecast(x) if d.accepted else np.zeros_like(y)
        row[name] = dict(status=d.status, exact=next_lab.correct(d), reused=bool(d.recalled),
                         fits=sum(n for _, n, _ in d.search.trials) if d.search else 0,
                         rivals=len(d.search.alternatives) if d.search else 0,
                         cost=sum(t[3] for t in d.trace), mae=float(np.mean(abs(y-forecast))))
    return row


def run():
    paired = {kind: [trial(seed, kind) for seed in range(10400, 10412)]
              for kind in ("delayed", "multiscale")}
    summary = {}
    for name in ("cold", "warm"):
        rows = [r[name] for batch in paired.values() for r in batch]
        summary[name] = {k: sum(r[k] for r in rows) for k in ("exact", "fits", "cost", "reused")}
        summary[name]["mae"] = float(np.mean([r["mae"] for r in rows]))
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
