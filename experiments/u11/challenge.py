"""Intentional cancellation, on a fresh and separately reported sample."""
import json
import numpy as np
from hkb import Language, LanguageChallenge, Source
from .grammar import assess, summarize


def observation(seed, k, *, evaluation=None, amplitude=1.45):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))
    order = rng.permutation(2)
    bias, gain = rng.uniform(-.1, .1), rng.uniform(.25, .35)

    def truth(matrix):
        x, y = matrix[:, order].T
        a, b = abs(x)+y, x**2+y
        if k == 12:
            return bias+gain*(a-b)*(abs(y)-y**2)
        z = (a, b, a-b)[k//4]
        return bias+gain*(z*x, z*y, z*z, z**3)[k % 4]

    def block(n, span, noise):
        x = rng.uniform(-span, span, (n, 2))
        return x, truth(x)+rng.normal(0, noise, n)
    args = (Source(f"cancel.{seed}.{k}"), block(48, amplitude if 8 <= k < 12 else 1., .00015),
            (block(40, 1.05, .00015), block(40, 1.1, .00015)))
    hidden = block(256, 1.35, 0)
    # A single fixed noisy value for each menu entry, across both policies.
    if k != 12:
        if evaluation is not None:
            hidden = (evaluation, truth(evaluation))
        return args, hidden, None
    menu = rng.uniform(-1, 1, (256, 2))
    menu[:16, 0] = rng.choice([-1., 1.], 16)*rng.uniform(1.05, 1.6, 16)
    rng.shuffle(menu, axis=0)
    noise = dict(zip(map(tuple, menu.tolist()), rng.normal(0, .00015, len(menu))))

    def read(x):
        return truth(x)+[noise[tuple(row)] for row in x]
    return args, hidden, LanguageChallenge(menu, read)


def trial(seed):
    lang = Language()
    training = []
    for group in (range(8), range(8, 12)):
        studies = []
        for k in group:
            args, hidden, _ = observation(seed, k)
            decision = lang.study(*args, budget=200000, reuse=True)
            studies.append(decision)
            training.append(assess(lang, decision, hidden))
        lang = lang.induce(studies)
    args, hidden, probe = observation(seed, 12)
    results = {}
    for method, challenge in (("none", None), ("first", LanguageChallenge(probe.menu, probe.read, "first")),
                              ("spread", probe)):
        d = lang.study(*args, challenge=challenge)
        results[method] = dict(**assess(lang, d, hidden), question=d.question)
    return dict(seed=seed, size=len(lang.definitions), training=summarize(training),
                failures=[k for k, s in enumerate(training) if s["status"] == "conditional"
                          and not s["passed"]], results=results)


def run():
    rows = [trial(seed) for seed in range(11800, 11820)]
    summary = {}
    for name in rows[0]["results"]:
        items = [r["results"][name] for r in rows]
        summary[name] = dict(**summarize(items), additional=sum(len(v["question"]) for v in items))
    return dict(summary=summary, paired=rows)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
