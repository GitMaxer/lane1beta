"""Follow-up. A structurally wrong approximation can survive narrow replication."""
import json
import numpy as np
from hkb.discovery import discover
from hkb.panels import Panel
from ..u06.gas import R
from .formulas import LAW, AXES
from .samples import cases


def simulate(kind, seed, *, wide=False):
    rng = np.random.default_rng(seed)
    selected = rng.integers(len(AXES))
    data = {}
    sizes = [("train", 64), ("a", 32), ("b", 32)]
    if not wide:
        sizes.append(("pool", 128))
    for part, n in [*sizes, ("test", 64)]:
        width = .5 if wide or part in ("pool", "test") else .15
        sensors = rng.uniform(1-width, 1+width, (6, n))
        x = sensors[selected]
        amount = rng.uniform(.7, 1.3, n)
        temperature = rng.uniform(240, 450, n)
        volume = rng.uniform(.015, .040, n)
        base = R*amount*temperature/volume
        ratio = 1+.23*x
        if kind == "cubic":
            ratio += .18*(x-1)**3
        elif kind == "quartic":
            ratio += .65*(x-1)**4
        elif kind == "unseen":
            ratio = 1+.23*rng.uniform(.5, 1.5, n)
        noise = rng.normal(0., .003, n)
        if part == "train":
            noise[rng.choice(n, 3, replace=False)] += [.13, -.09, .11]
        zero = np.zeros(n)
        data[part] = {"n": ("mol", amount, zero), "T": ("K", temperature, zero),
                      "V": ("m3", volume, zero),
                      **{role: ("1", value, zero) for role, value in zip(AXES, sensors)},
                      "P": ("Pa", base*(ratio+noise), .003*base)}
    return AXES[selected], data


def trial(kind, seed):
    _, data = simulate(kind, seed)

    def panel(part, **kwargs):
        return Panel(LAW, cases((LAW,), f"{kind}.{seed}.{part}", data[part], **kwargs))

    train = panel("train")
    choice = discover(train).choose()
    a, b = panel("a"), panel("b")
    narrow = choice.audit(a, b)
    decisions = dict.fromkeys(("narrow", "random", "directed"), narrow)
    if narrow.revision:
        pool = panel("pool", hide="P")
        random = np.random.default_rng(seed+50).choice(128, 32, replace=False)
        directed = choice.challenge(train, pool, 32)
        for method, ix in (("random", random), ("directed", directed)):
            checks = panel("pool", indices=ix)
            assert checks.subjects == tuple(pool.subjects[i] for i in ix)
            decisions[method] = choice.audit(a, b, challenge=checks)
    test = panel("test", hide="P")
    predictions = {k: decision.predict(test) for k, decision in decisions.items()}
    y = data["test"]["P"][1]
    result = {}
    for k, pred in predictions.items():
        err = abs(pred-y)/test.base
        result[k] = dict(admitted=bool(decisions[k].revision), mae=float(err.mean()),
                         compatible=float(np.mean(err <= .006)),
                         extra=32*int(len(decisions[k].checks) == 3))
    return result


def run():
    paired = {k: [trial(k, seed) for seed in range(7300, 7320)] for k in ("linear", "cubic")}
    summary = {}
    for k, batch in paired.items():
        summary[k] = {}
        for m in batch[0]:
            rows = [r[m] for r in batch]
            summary[k][m] = dict(admitted=sum(r["admitted"] for r in rows),
                                 failed=sum(r["admitted"] and r["compatible"] < .8 for r in rows),
                                 queries=sum(r["extra"] for r in rows),
                                 mae=float(np.mean([r["mae"] for r in rows])),
                                 compatible=float(np.mean([r["compatible"] for r in rows])))
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
