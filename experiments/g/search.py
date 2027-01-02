"""Paired retrieval with exact queries, novel questions and held-out entities."""
import json
import numpy as np
from hkb.core import Fact, Role, Map, digest
from hkb.connectome import Builder, entity
from hkb.coordinates import Axis
from hkb.witness import Source
from goa.atlas import Interpreter, Question, Term, State
from goa.consequences import Trials, induce, substitutions

AXES = (Axis("angle", "1", "circle", "rad", scale=float(np.pi), period=(float(2*np.pi),)),
        Axis("length", "1", "line", "m"), Axis("surface", "1", "line", "1"))
LINEAR = Axis("linear", "1", "line", "rad", scale=float(np.pi))
GOALS = ("turn", "reach", "combined")


def features(row):
    angle, length, surface = map(float, row)
    return dict(zip((*AXES, LINEAR), [(angle,), (length,), (surface,), (angle,)]))


def sample(rng, n):
    return rng.uniform([0., 0., 0.], [2*np.pi, 1., 1.], size=(n, 3))


def observe(rng, x, goal):
    # All entities undergo the same six probes within a trial. New source rotates
    # the sensors. The orbit has chord distances, so arc distance is imperfect.
    a, d, z = x.T
    r, gain = ((1., .42), (.14, 2.), (.65, 1.4))[GOALS.index(goal)]
    signals = np.column_stack([r*np.cos(a), r*np.sin(a), gain*d,
                               .08*d*np.cos(a), .04*z, .05*np.sin(a*2)])
    q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    return signals@q + rng.normal(size=6) + rng.normal(0, .003, (len(x), 6))


def calibration(seed, goal, block):
    rng = np.random.default_rng(seed)
    x = sample(rng, 24)
    prefix = f"{goal}/{block}"
    subjects = tuple(f"{prefix}/x{i}" for i in range(len(x)))
    actions = tuple(f"{prefix}/a{i}" for i in range(6))
    return (Trials(Source(prefix), actions, subjects,
                   tuple(map(tuple, observe(rng, x, goal)))),
            dict(zip(subjects, map(features, x))))


def make_graph(x, known, goal):
    n = len(x)
    world = Map({str(i): "item" for i in range(n)}, (Role(goal, "item", "item"),),
                tuple(Fact(str(i), "lab", str(i), goal, str(j), "observed")
                      for i, j in known.items()))
    b = Builder()
    b.ingest(world, "test")
    ids = tuple(entity("test", str(i)) for i in range(n))
    for k, row in zip(ids, x):
        for axis, value in features(row).items():
            axis.attach(b, k, value, sources=("settings",))
    return world, b.freeze(), ids


def queries(seed):
    engine = Interpreter()
    state = State(3)
    records, fits = [], {}
    for g, goal in enumerate(GOALS):
        fit = induce(goal, "lab", AXES, calibration(seed+g*3, goal, 0),
                     calibration(seed+g*3+1, goal, 1), tolerance=.35)
        fits[goal] = dict(weights={t.axis.name: t.weight for t in fit.question.terms},
                          error=fit.audit_error)
        rng = np.random.default_rng(seed+g*3+2)
        x = sample(rng, 96)
        y = observe(rng, x, goal)
        candidates = np.arange(64)
        truth = {i: int(np.argmin(np.linalg.norm(y[candidates]-y[i], axis=1)))
                 for i in range(64, 96)}
        known = {i: j for i, j in truth.items() if i % 4 == 0}
        world, graph, ids = make_graph(x, known, goal)
        role = entity("role/test", goal)
        term_sets = {"C": (LINEAR, *AXES[1:]), "D": AXES,
                     "E": ((AXES[0],), (AXES[1],), AXES[:2])[g]}
        questions = {k: Question(goal, "lab", tuple(map(Term, terms)))
                     for k, terms in term_sets.items()}
        questions["F"] = fit.apply(ids)
        for i in truth:
            base = world.lookup("lab", str(i), goal)
            exact = graph.lookup("lab", ids[i], role)
            answers = {"A": int(base[0].obj) if base else None,
                       "B": ids.index(exact[0][0]) if exact else None}
            traces = {}
            for arm, question in questions.items():
                status, result = engine.answer(graph, "lab", ids[i], role,
                    search=(question, state, ids[:64]))
                if status == "observed":
                    answers[arm] = ids.index(result[0][0])
                else:
                    answers[arm] = ids.index(result.best) if result.best else None
                    traces[arm] = result.request
            records.append(dict(seed=seed, goal=goal, row=i, observed=i in known,
                                truth=truth[i], answers=answers, requests=traces))
    return records, fits


def count(rows, arm):
    n = len(rows)
    attempted = sum(row["answers"][arm] is not None for row in rows)
    hit = sum(row["answers"][arm] == row["truth"] for row in rows)
    return dict(n=n, right=hit, wrong=attempted-hit, unknown=n-attempted,
                precision=hit/attempted if attempted else None, coverage=attempted/n)


def functional():
    # New action reveals that one apparent substitution was context-specific.
    ids = ("coin", "button", "stone", "disc", "pin")
    a = Trials(Source("lab1"), ("fit", "carry"), ids,
               ((1, 0), (1, 0), (0, 1), (0, 1), (.5, .5)))
    b = Trials(Source("lab2"), ("seat", "conduct"), ids,
               ((1, 1), (1, 0), (.1, 0), (.1, 0), (0, 0)))
    return substitutions(a, b, tolerance=.05)


def study():
    rows, fits = [], []
    for seed in range(23000, 23120, 10):
        items, models = queries(seed)
        rows.extend(items)
        fits.append(models)
    known = [r for r in rows if r["observed"]]
    novel = [r for r in rows if not r["observed"]]
    if any(r["answers"]["A"] != r["answers"]["B"] for r in rows):
        raise AssertionError("index changed an observation")
    def report(group):
        return {k: count(group, k) for k in "ABCDEF"}
    paired = [sum(int(r["answers"]["F"] == r["truth"])-int(r["answers"]["E"] == r["truth"])
                  for r in novel if r["seed"] == seed) for seed in sorted({r["seed"] for r in rows})]
    return dict(all=report(rows), common=report(known), novel=report(novel),
                by_goal={g: report([r for r in novel if r["goal"] == g]) for g in GOALS},
                F_minus_E_by_seed=paired, fits=fits, substitutions=functional(),
                decision_pin=digest(rows))


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
