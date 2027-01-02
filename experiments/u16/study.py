"""Preregistered main comparison. Each row is a complete paired world."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .session import paired
from .worlds import MECHANISMS, World

VARIANTS = ("full", "random", "fixed", "single", "quartic", "sparse")
NOISE = .0003
ROOT = Path(__file__).resolve().parents[2]/"evidence"/"u16"


def summarize(logs):
    n = len(logs)
    passed = [r for r in logs if r["issued"]]
    correct = sum(r["success"] for r in logs)
    return dict(n=n, issued=len(passed), success=correct, failed=len(passed)-correct,
                rms=float(np.sqrt(np.mean([r["rms"]**2 for r in logs]))),
                issued_rms=(float(np.sqrt(np.mean([r["rms"]**2 for r in passed]))) if passed else None),
                events=sum(r["event"] is not None for r in logs),
                predictions=sum(r["predicted"] is not None for r in logs),
                hits=sum(r["hit"] for r in logs),
                absences=sum(r["event"] is None for r in logs),
                absent_correct=sum(r["event"] is None and r["predicted"] is None for r in passed),
                states=dict(Counter(r["state"] for r in logs)))


def paired_interval(rows, a, b):
    blocks = sorted(set(r["seed"] for r in rows))
    values = np.array([np.mean([int(r["runs"][a]["success"])-int(r["runs"][b]["success"])
                                for r in rows if r["seed"] == seed]) for seed in blocks])
    rng = np.random.default_rng(16)
    estimates = rng.choice(values, (4000, len(blocks))).mean(axis=1)
    return [float(values.mean()), *np.quantile(estimates, [.025, .975]).tolist()]


def run():
    rows = []
    for seed in range(16000, 16020):
        for mechanism in MECHANISMS:
            for noise in (0., NOISE):
                world = World(seed, mechanism, noise)
                sessions = paired(world, VARIANTS, seed)
                hidden = world.reveal()
                runs = {name: session.score(hidden) for name, session in sessions.items()}
                rows.append(dict(seed=seed, mechanism=mechanism, noise=noise, runs=runs))

    def aggregate(group):
        return {name: summarize([r["runs"][name] for r in group]) for name in VARIANTS}
    return dict(summary=aggregate(rows), readings_per_method=548*len(rows),
                by_mechanism={m: aggregate([r for r in rows if r["mechanism"] == m])
                              for m in MECHANISMS},
                by_noise={str(x): aggregate([r for r in rows if r["noise"] == x]) for x in (0., NOISE)},
                differences={b: paired_interval(rows, "full", b) for b in VARIANTS[1:]}, paired=rows)


def save(name, result):
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT/(name+".json")).write_text(json.dumps(result, separators=(",", ":"), allow_nan=False)
                                   +"\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    save("study", run())
