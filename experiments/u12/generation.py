"""Third-generation induction from four separately measured contexts."""
import json
import numpy as np
from hkb.language import pretty, X, Y
from hkb.temporal import rms
from hkb.typed import bind_roles, polynomial
from hkb.validity import Sample
from hkb.witness import Source, Unresolved
from ..u11.grammar import boot, mechanism


def teach():
    second = boot()[0][2]
    studies = []
    for i in range(4):
        rng = np.random.default_rng(12600+i)

        def sample():
            a = rng.uniform(-1, 1, (64, 2))
            x, y = a.T
            g = mechanism(x, y, 2, 0)
            return a, (g+x, g+y, g-x, g*y)[i]

        studies.append(second.study(Source("school."+str(i)), sample(), (sample(), sample()),
                                    budget=100000, reuse=True))
    return second, second.induce(studies)


def trial(language, seed, arity):
    rng = np.random.default_rng(seed)
    roles = rng.permutation(5)[:3]
    units = tuple("m" if j == roles[2] else "1" for j in range(5))
    target = "m" if arity == 3 else "1"

    def panel(n, key):
        data = rng.uniform(-1., 1., (n, 5))
        x, y, z = data[:, roles].T
        value = mechanism(x, y, 2, 0)
        if arity == 3:
            value *= z
        return Sample.read(Source(str(seed)+key), data, .1+.35*value, units)

    opening = panel(64, "open")
    audits = panel(32, "a"), panel(32, "b")
    try:
        fit = bind_roles(language, opening, audits, target)
    except Unresolved as e:
        return dict(status=str(e))
    test = panel(128, "test")
    pred = fit.predict(language, test.inputs, units=units, mode="lab")
    root = min(language.definitions[0].origin.groups)
    try:
        fit.predict(language.without(root), test.inputs, units=units, mode="lab")
        blocked = False
    except Unresolved:
        blocked = True
    correct = set(fit.roles[:2]) == set(roles[:2]) and fit.roles[2:] == tuple(roles[2:arity])
    return dict(status="conditional", correct=correct, blocked=blocked,
                rms=rms(pred-test.outputs), tested=fit.tested, rejected=fit.rejected)


def run():
    second, third = teach()
    rows, summary = {}, {}
    for name, lang in (("second", second), ("third", third)):
        for arity in (2, 3):
            key = name+str(arity)
            batch = [trial(lang, seed, arity) for seed in range(12200, 12220)]
            rows[key] = batch
            summary[key] = dict(admitted=sum(r["status"] == "conditional" for r in batch),
                                correct=sum(r.get("correct", False) for r in batch),
                                blocked=sum(r.get("blocked", False) for r in batch))
    grid = np.arange(-1., 2.)
    return dict(summary=summary, paired=rows, operator=pretty(third.definitions[-1].body),
                exact=polynomial(("sq", X)) == polynomial(("*", X, X)),
                grid_equal=bool(np.all(grid**3 == grid)),
                grid_proof=polynomial(("cube", X)) == polynomial(X))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
