"""Known U11 failure. Separate diagnostic with new questions, no test-guided fit."""
import json
import numpy as np
from hkb.language import Language, pretty
from hkb.refutation import explore
from hkb.temporal import rms
from hkb.theories import FIT
from hkb.validity import Sample
from hkb.witness import Source
from ..u11.challenge import observation


def trial(seed):
    lang = Language()
    studies = [lang.study(*observation(seed, k)[0], budget=200000, reuse=True) for k in range(8)]
    lang = lang.induce(studies)
    (source, train, audits), _, _ = observation(seed, 11)
    opening = Sample.read(source, *train)
    rng = np.random.default_rng(seed+50)
    menu = rng.uniform(-2, 2, (512, 2))
    noise = rng.normal(0., .00015, len(menu))

    def read(i):
        _, (_, y), _ = observation(seed, 11, evaluation=menu[[i]])
        return y[0]+noise[i]

    plans = {k: explore(opening, menu, Source("new"), read, policy=k, seed=seed+3,
                        language=lang, search_limit=200000)
             for k in ("random", "cover", "adaptive")}
    decisions = {}
    for k, p in plans.items():
        union = opening.inputs+p.extra.inputs, opening.outputs+p.extra.outputs
        decisions[k] = lang.study(Source(source.name, ("new",)), union, audits, budget=200000,
                                  reuse=True)
    grid = np.linspace(-2, 2, 257)
    x = np.column_stack((np.repeat(grid, len(grid)), np.tile(grid, len(grid))))
    _, (_, truth), _ = observation(seed, 11, evaluation=x)
    original = plans["adaptive"].original.predict(x)
    results = {}
    for k, d in decisions.items():
        pred = lang.predict(d, x) if d.status == "conditional" else None
        results[k] = dict(detected=len(plans[k].surprises), status=d.status,
                          tested=plans[k].tested+d.tested, questions=plans[k].indices,
                          rms=rms(pred-truth) if pred is not None else None,
                          endpoint=float(pred[-1]) if pred is not None else None,
                          expression=pretty(lang.expand(d.expression)) if pred is not None else "")
    return dict(seed=seed, original=rms(original-truth), endpoint=float(original[-1]),
                reference=float(truth[-1]), results=results)


def run():
    paired = [trial(seed) for seed in (11806, 11808, *range(11900, 11920))]
    summary = {}
    for k in paired[0]["results"]:
        batch = [r["results"][k] for r in paired]
        summary[k] = dict(detected=sum(r["detected"] > 0 for r in batch),
                          passed=sum(r["rms"] is not None and r["rms"] <= FIT for r in batch),
                          refused=sum(r["rms"] is None for r in batch))
    return dict(paired=paired, summary=summary)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
