"""Independent generator. Only paired role values and responses go to the learner."""
from collections import Counter
import json
import numpy as np
from hkb.language import Language, calls, pretty
from hkb.witness import Source, Unresolved
from hkb.temporal import rms
from hkb.theories import FIT


def mechanism(x, y, stage, kind, other=False):
    sign = -1 if other else 1
    a = x**2 + sign*y
    b = abs(x) + sign*y
    h = a*(abs(y) + sign*x)
    reverse = (y**2 + sign*x)*b
    if stage == 2:
        if kind == 3:
            return (h > .1).astype(float)
        return (h*reverse, h+(y**2+sign*x), h-b)[kind]
    part = (a, b)[kind//4] if stage == 0 else h
    return (part*x, part*y, part**2, part**3)[kind % 4]


def task(seed, stage, kind, other=False, shift=False):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stage, kind)))
    order = rng.permutation(2)
    gain = rng.choice([-1., 1.])*rng.uniform(.24, .38)
    bias = rng.uniform(-.2, .2)

    def sample(n, scale, noise, flip=False):
        x = rng.uniform(-scale, scale, (n, 2))
        value = mechanism(*x[:, order].T, stage, kind, other)
        return x, bias+(-gain if flip else gain)*value+rng.normal(0, noise, n)
    source = Source(f"station.{seed}.{stage}.{kind}")
    train = sample(64, 1, .00015)
    audits = (sample(40, 1.05, .00015), sample(40, 1.1, .00015, shift))
    return (source, train, audits), sample(256, 1.35, 0)


def boot(other=False, *, reassociate=True):
    seed = 11150 if other else 11100
    base = Language()
    steps, records, languages = [], [], [base]
    for stage, count in enumerate((8, 4)):
        current = []
        for i in range(count):
            args, hidden = task(seed+i, stage, i, other)
            s = languages[-1].study(*args, budget=200000)
            current.append(s)
            err = (rms(languages[-1].predict(s, hidden[0])-hidden[1])
                   if s.status == "conditional" else None)
            records.append(dict(source=args[0].name, status=s.status, tested=s.tested,
                                stage=stage, errors=s.errors, hidden=err,
                                expression=pretty(s.expression) if s.expression else None))
        steps.extend(current)
        languages.append(languages[-1].induce(current, reassociate=reassociate))
    full = languages[-1]
    whole = Language(full.induce(steps, whole=True).definitions[len(full.definitions):])
    return (*languages, whole), records


def registry(lang):
    return [dict(name=d.name, body=pretty(d.body), expanded=pretty(lang.expand(d.body)),
                 proofs=d.proofs, groups=sorted(d.origin.groups), saving=d.saving)
            for d in lang.definitions]


def assess(lang, decision, hidden):
    x, y = hidden
    accepted = decision.status == "conditional"
    forecast = lang.predict(decision, x) if accepted else np.zeros_like(y)
    return dict(status=decision.status, tested=decision.tested,
                passed=accepted and rms(forecast-y) <= FIT, mae=float(np.mean(abs(forecast-y))),
                rms=rms(forecast-y) if accepted else None)


def withdrawn(lang, d, x):
    try:
        lang.predict(d, x)
    except Unresolved:
        return True
    return False


def summarize(rows):
    return dict(status=dict(Counter(r["status"] for r in rows)),
                correct=sum(r["passed"] for r in rows),
                false=sum(r["status"] == "conditional" and not r["passed"] for r in rows),
                mae=float(np.mean([r["mae"] for r in rows])),
                max_rms=max((r["rms"] for r in rows if r["rms"] is not None), default=None),
                tested=sum(r["tested"] for r in rows))


def run():
    (base, first, second, whole), training = boot()
    (_, _, other, _), other_training = boot(True)
    syntactic = boot(reassociate=False)[0][2]
    methods = dict(syntactic=syntactic, cold=base, whole=whole, first=first, second=second, unrelated=other)
    # A branch with independent roots is present only for the withdrawal tests.
    union = Language(second.definitions+other.definitions)
    victims = (first.definitions[0].origin.groups,
               second.definitions[-1].origin.groups-set().union(
                   *(d.origin.groups for d in first.definitions)),
               other.definitions[0].origin.groups)
    sources = [min(v) for v in victims]
    rows, controls = [], []
    for seed in range(11200, 11220):
        for kind in range(3):
            args, hidden = task(seed, 2, kind)
            decisions = {n: l.study(*args) for n, l in methods.items()}
            row = dict(seed=seed, kind=kind, results={n: assess(methods[n], s, hidden)
                                                      for n, s in decisions.items()})
            d = decisions["second"]
            if d.status == "conditional":
                row["law"] = pretty(d.expression)
                row["sizes"] = [calls(d.expression), calls(second.expand(d.expression))]
                row["blocked"] = [withdrawn(union.without(g), d, hidden[0]) for g in sources]
            rows.append(row)
        controls.append([second.study(*task(seed, 2, k, shift=s)[0]).status
                         for k, s in ((3, False), (1, True))])
    return dict(training=training, control_training=other_training,
                registry=registry(second), foreign=registry(other),
                syntax_only=len(syntactic.definitions), whole=len(whole.definitions), withdrawals=sources,
                summary={n: summarize([r["results"][n] for r in rows]) for n in methods},
                controls=controls, paired=rows)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
