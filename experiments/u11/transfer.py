"""Follow-up to 11200. Vary the curriculum, widen search and use HKB 10."""
import json
import numpy as np
from hkb import TemporalMemory, Source
from hkb.language import Language, pretty
from hkb.role_law import learn_residual
from hkb.temporal import rms
from hkb.theories import FIT
from hkb.witness import Unresolved
from ..u10.lab import Lab, PORTS
from .grammar import boot, task, assess, summarize, mechanism


def curriculum(seed, *, reuse=False, wider=False):
    choice = np.random.default_rng(seed)
    names = ("abs", "square", "cube")
    i, j = choice.choice(3, 2, replace=False).tolist()
    sa, sb, order = choice.choice([-1, 1], 3).tolist()
    op = choice.choice(["*", "+", "-"]).item()

    def pair(x, y):
        p = (abs(x), x**2, x**3)[i]+sa*y
        q = (abs(x), x**2, x**3)[j]+sb*y
        return p, q

    def combined(x, y):
        a = pair(x, y)[0]
        b = (pair(y, x) if order == 1 else pair(x, y))[1]
        return {"*": a*b, "+": a+b, "-": a-b}[op]

    def sample(k):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(k,)))
        roles = rng.permutation(2)
        b, g = rng.uniform(-.1, .1), rng.uniform(.25, .35)

        def block(n, span, noise):
            inputs = rng.uniform(-span, span, (n, 2))
            x, y = inputs[:, roles].T
            h = combined(x, y)
            if k < 12:
                z = pair(x, y)[k//4] if k < 8 else h
                out = (z*x, z*y, z*z, z**3)[k % 4]
            elif k == 12:
                out = h*combined(y, x)
            else:
                out = pair(x, y)[0]+x
            return inputs, b+g*out+rng.normal(0, noise, n)
        span = 1.45 if wider and 8 <= k < 12 else 1.
        return (Source(f"family.{seed}.{k}"), block(48, span, .00015),
                (block(40, 1.05, .00015), block(40, 1.1, .00015))), block(256, 1.35, 0)
    languages = {"cold": Language()}
    current = languages["cold"]
    training = []
    for name, ids in (("first", range(8)), ("second", range(8, 12))):
        studies = [current.study(*sample(k)[0], budget=200000, reuse=reuse) for k in ids]
        current = current.induce(studies)
        languages[name] = current
        training.append(dict(accepted=sum(s.status == "conditional" for s in studies),
                             tested=sum(s.tested for s in studies), size=len(current.live),
                             operators=[pretty(current.expand(d.body)) for d in current.live.values()]))

    def test(k):
        args, hidden = sample(k)
        return {n: assess(lang, lang.study(*args), hidden) for n, lang in languages.items()}
    return dict(seed=seed, setup=[names[i], names[j], sa, sb, order, op],
                training=training, hard=test(12), simple=test(13))


def dynamic(lang, seed):
    plant = Lab(seed, "linear")
    memory = TemporalMemory().learn(plant.schedule, plant.read, seed=seed)
    parent = memory.resolve(plant.rig)
    if parent is None:
        return dict(seed=seed, status="no_parent", passed=False)
    mapping = {(m.port, m.order): i for i, m in enumerate(parent.basis.modes)}
    axes = tuple(mapping[PORTS[i], 0] for i in (plant.a, plant.b))

    def block(k, n):
        rng = plant.rng(81, k)
        commands = plant._commands(rng, n)
        fast, _, b, _ = np.array([plant._latent(w) for w in commands]).transpose(1, 0, 2)
        target = plant.slope*fast+.23*mechanism(fast, b, 2, 1)
        if k != 3:
            target += rng.normal(0, .00015, target.shape)
        return commands, target

    law = learn_residual(memory, plant.rig, lang, Source(f"extra.{seed}"), axes,
                         block(0, 3), (block(1, 2), block(2, 2)))
    d = law.decision
    row = dict(seed=seed, status=d.status, tested=d.tested, errors=d.errors, passed=False)
    if d.status == "conditional":
        x, y = block(3, 8)
        error = rms(law.forecast(memory, plant.rig, lang, x)-y)
        row.update(rms=error, passed=error <= FIT, parent=rms(parent.forecast(x)-y),
                   law=pretty(d.expression), blocked=False)
        try:
            law.forecast(memory.without(plant.rig.sources[0].name), plant.rig, lang, x)
        except Unresolved:
            row["blocked"] = True
    return row


def run():
    (base, first, second, _), _ = boot()
    broad = []
    for kind in range(3):
        args, hidden = task(11200, 2, kind)
        broad.append({n: assess(l, l.study(*args, budget=200000), hidden)
                      for n, l in (("cold", base), ("first", first), ("second", second))})
    rows = [curriculum(seed) for seed in range(11500, 11520)]
    summary = {k: {n: summarize([r[k][n] for r in rows]) for n in rows[0][k]}
               for k in ("hard", "simple")}
    return dict(broad=broad, summary=summary, families=rows,
                dynamic=[dynamic(second, seed) for seed in range(11600, 11612)])


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
