"""Paired feedback trials. Truth is accessed only after candidates are frozen."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from hkb import TheoryHabitat
from hkb.decomposition import topological
from hkb.experimental import Gap
from hkb.feedback import Feedback
from hkb.constitutive import Response
from hkb.temporal import rms
from .worlds import Circuit

ROOT = Path(__file__).resolve().parents[2]/"evidence"/"u18"
CASES = ("line", "loop", "cascade", "ring", "coupled")
METHODS = ("linear", "random", "active")
BASIC = Feedback((Response((), ()),)*3)


def save(name, data):
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT/(name+".json")).write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n",
                                    encoding="utf-8")
    print(json.dumps(data["summary"], indent=2))


def cost(budget):
    return 12*(24+18+budget+16+32+16+24)


def interval(delta):
    a = np.asarray(delta, dtype=float)
    means = np.random.default_rng(18).choice(a, (4000, len(a))).mean(axis=1)
    return [float(a.mean()), *np.quantile(means, [.025, .975]).tolist()]


def research(lab, *, book=None, parents=(), policy="scratch", budget=48, rng=None,
             repair=False):
    book = book or TheoryHabitat()
    trial = book.research(lab.calibration(), lab.menu, lab.measure, parents=parents,
                          policy=policy, budget=budget, rng=rng, repair=repair)
    log = dict(state=trial.reason, request=trial.request, resolved=trial.resolved,
               inventions=trial.inventions, questions=len(trial.history),
               actions=dict(Counter(t.purpose for t in trial.history)))
    if trial.model is None:
        return log, None
    model = trial.model
    log["edges"], log["components"] = model.network.edges, model.network.components
    log["parents"] = [parents.index(key) if key else None for key in model.inherited]
    log["terms"] = [op.terms for op in model.network.operators]
    try:
        version = model.audit(*lab.audits())
        log["max_audit"] = max(map(max, version.errors))
        if not version.passed:
            log.update(state="audit_failed", request="replicate")
            return log, None
    except Gap as gap:
        log.update(state=str(gap), request=gap.request)
        return log, None
    book.register(version)
    log["state"] = "issued"
    return log, version


def score(lab, sessions):
    predictions = {}
    for method, (_, edition) in sessions.items():
        network = edition.model.network if edition else BASIC
        predictions[method] = [network.simulate(lab.setup, rows,
                                  initial=lab.initial if j == 2 else None)
                               for j, rows in enumerate(lab.test)]
    truth = lab.reveal()
    result = {}
    for k, (log, version) in sessions.items():
        errors = [rms(p-y) for p, y in zip(predictions[k], truth)]
        result[k] = dict(log, errors=errors,
                         correct_edges=version is not None and version.model.network.edges == lab.edges,
                         success=version is not None and max(errors) <= .02)
    return result


def summarize(logs):
    return dict(n=len(logs), issued=sum(t["state"] == "issued" for t in logs),
        success=sum(t["success"] for t in logs), exact_graph=sum(t["correct_edges"] for t in logs),
        rms=[rms([t["errors"][j] for t in logs]) for j in range(3)],
        questions=sum(t["questions"] for t in logs), states=dict(Counter(t["state"] for t in logs)))


def run():
    rows = []
    for seed in range(18000, 18012):
        for case in CASES:
            lab = Circuit(seed, case)
            sessions = {"linear": research(lab, policy="linear"),
                        "random": research(lab, rng=np.random.default_rng(seed)),
                        "active": research(lab)}
            adjacency = np.zeros((3, 3))
            for i, j in lab.edges:
                adjacency[i, j] = 1.
            try:
                topological(adjacency)
                cycle = False
            except Gap:
                cycle = True
            rows.append(dict(seed=seed, case=case, truth=lab.edges, cycle=cycle,
                             runs=score(lab, sessions)))
    delta = interval([np.mean([int(r["runs"]["active"]["success"])
                               -int(r["runs"]["random"]["success"])
                               for r in rows if r["seed"] == seed]) for seed in range(18000, 18012)])
    return dict(summary={k: summarize([r["runs"][k] for r in rows]) for k in METHODS},
                cycles=sum(r["cycle"] for r in rows), delta=delta,
                per_method=cost(48)*len(rows), paired=rows)


if __name__ == "__main__":
    save("study", run())
