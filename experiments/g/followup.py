"""Re-evaluate on new blocks after seeing the two failures in the original run."""
import json
import numpy as np
from hkb.coordinates import Axis
from hkb.connectome import Builder
from hkb.witness import Unresolved
from goa.atlas import Interpreter, State
from goa.consequences import select, induce
from goa.discovery import investigate, challenge
from .search import GOALS, AXES, features, sample, observe, calibration
from .drum import topology, make, TOL

CHORD = Axis("chord", "1", "line", "1", 2)


def embed(point):
    angle, = point[AXES[0]]
    return {**point, CHORD: (float(np.cos(angle)), float(np.sin(angle)))}


def compare():
    scores = []
    for seed in range(25000, 25120, 10):
        for g, goal in enumerate(GOALS):
            source = []
            for block in (0, 1):
                trials, coordinates = calibration(seed+g*3+block, goal, block)
                source.append((trials, {k: embed(v) for k, v in coordinates.items()}))
            fixed = induce(goal, "lab", AXES, *source, tolerance=.35)
            selected = select(goal, "lab", (AXES, (CHORD, *AXES[1:])), *source, tolerance=.35)
            rng = np.random.default_rng(seed+g*3+2)
            x = sample(rng, 96)
            b = Builder()
            ids = []
            for i, row in enumerate(x):
                ids.append(b.register(str(seed), str(i), "item"))
                for a, v in embed(features(row)).items():
                    a.attach(b, ids[-1], v, sources=("input",))
            graph = b.freeze()
            engine = Interpreter()
            indices = [i for i in range(64, 96) if i % 4]
            predictions = {}
            for name, fit in (("fixed", fixed), ("selected", selected)):
                q = fit.apply(ids)
                predictions[name] = [engine.rank(graph, q, State(3), ids[i], ids[:64]).best
                                     for i in indices]
            y = observe(rng, x, goal)
            target = [ids[np.argmin(np.linalg.norm(y[:64]-y[i], axis=1))] for i in indices]
            scores.append(dict(seed=seed, goal=goal, n=len(target),
                axes=[t.axis.name for t in selected.question.terms],
                **{name: sum(i == j for i, j in zip(row, target))
                   for name, row in predictions.items()},
                abstain=sum(i is None for row in predictions.values() for i in row)))
    return {goal: {k: sum(row[k] for row in scores if row["goal"] == goal)
                   for k in ("fixed", "selected", "n", "abstain")} for goal in GOALS}, scores


def transfer():
    report = {}
    for seed in range(26000, 26024):
        p = float([240, 300, 360][seed % 3])
        blocks = [make(seed, p, "variable", i) for i in range(3)]
        study = investigate(topology(2*seed, (p,)), blocks[0], tolerance=TOL)
        study = study.verify(blocks[1]).verify(blocks[2])
        for condition in ("stable", "before", "after"):
            panel = make(seed, p, "shift" if condition == "before" else "variable", 3)
            test = make(seed, p, "variable" if condition == "stable" else "shift", 4, 32)
            for policy in ("none", "random", "directed"):
                row = report.setdefault(condition+"/"+policy, dict(questions=0, allowed=0,
                                        wrong_admissions=0, answers=0, wrong_answers=0))
                candidate = study
                if policy != "none":
                    planned = challenge(study, panel.cases, panel.source,
                                        random_seed=seed if policy == "random" else None)
                    row["questions"] += 1
                    try:
                        candidate = planned.restrict(panel.outputs[panel.cases.index(planned.case)])
                    except Unresolved:
                        continue
                candidate.origin.separate(test.origin)
                row["allowed"] += 1
                errors = candidate.issue(test.cases).errors(test)
                row["wrong_admissions"] += int(max(errors) > TOL)
                row["answers"] += len(errors)
                row["wrong_answers"] += sum(e > TOL for e in errors)
    return report


if __name__ == "__main__":
    metrics, paired = compare()
    print(json.dumps(dict(metrics=metrics, transfer=transfer(), paired=paired),
                     indent=2, allow_nan=False))
