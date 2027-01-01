"""Registered U08 comparison. The simulator is called only after planning."""
from collections import Counter
from itertools import combinations
import json
import numpy as np
from hkb import ground, plan_interventions
from .chamber import Chamber, CAUSAL, CONTROLS, KINDS, STRESS, POWERS, ROLES


def _answer(a):
    return [a.role, a.power] if a else None


def _record(result):
    return dict(status=result.status, answer=_answer(result.anchor),
                pairs=sum(len(c.request.signs) for c in result.checks),
                states=[c.state for c in result.checks])


def _score(row, study, rig, kind, decisions):
    driver = CAUSAL.index(kind)
    role = rig.names[driver]
    row["truth"] = [role, POWERS[driver]]
    panel, y, masked, x = rig.test(kind)
    guess = study.anchors[0]
    naive = panel.predict(study.coordinate.laws[0])*(
        1 + study.coordinate.intercept +
        study.coordinate.slope*guess.project(panel.columns[guess.role, guess.unit]))
    predictions = dict(baseline=panel.base, observational=naive)
    for method, result in decisions.items():
        predictions[method] = result.predict(panel)
        if result.anchor and result.anchor.role == role:
            estimate = result.estimate(masked)
            valid = np.isfinite(estimate)
            row[method]["inverse_n"] = int(valid.sum())
            row[method]["inverse_sum"] = float(np.sum(abs(estimate[valid]/x[valid]-1)))
    row["error"] = {m: float(np.mean(abs(p-y)/panel.base)) for m, p in predictions.items()}


def _exhaustive(study, row):
    # Every missing contender is an unconditional refusal. The only complete
    # subset equals the active selection, and request permutations are keyed
    # per role, independently of selection order.
    needed = {a.role for a in study.contenders}
    if len(needed) != 3:
        raise ValueError("the enumeration shortcut requires exactly three contenders")
    errors, exact = [], 0
    for subset in combinations(ROLES, 3):
        complete = set(subset) == needed
        exact += int(complete and row["active"]["answer"] == row["truth"])
        errors.append(row["error"]["active" if complete else "baseline"])
    return dict(n=len(errors), exact=exact, error=float(np.mean(errors)))


def trial(seed):
    rig = Chamber(seed)
    study = ground(rig.train, ROLES)
    plans = {p: plan_interventions(study, 3, seed=seed, policy=p) for p in ("active", "random")}
    rows = {}
    for kind in KINDS:
        decisions = {p: design.audit(rig.reader(kind)) for p, design in plans.items()}
        row = {p: _record(d) for p, d in decisions.items()}
        row["observational"] = dict(answer=_answer(study.anchors[0]))
        if kind in CAUSAL:
            _score(row, study, rig, kind, decisions)
            row["all_triples"] = _exhaustive(study, row)
        if kind in (*CAUSAL, STRESS):
            decision = decisions["active"]
            row["followup"] = (_record(decision.recheck(rig.reader(kind)))
                               if decision.revision else None)
        if kind == STRESS:
            faulty = rig.reader("persistent_pickup")
            row["persistent"] = _record(plans["active"].confirm(faulty, faulty))
        rows[kind] = row
    return dict(seed=seed, plans={p: design.selected for p, design in plans.items()},
                anchors=[vars(a) for a in study.anchors], worlds=rows)


def _summary(runs):
    positives = [r["worlds"][k] for r in runs for k in CAUSAL]
    negatives = [r["worlds"][k] for r in runs for k in CONTROLS]
    total = {}
    for p in ("observational", "random", "active"):
        stats = dict(exact=sum(r[p]["answer"] == r["truth"] for r in positives),
                     wrong=sum(r[p]["answer"] not in (None, r["truth"]) for r in positives),
                     false_controls=sum(r[p]["answer"] is not None for r in negatives),
                     pairs=sum(r[p].get("pairs", 0) for r in positives))
        if p != "observational":
            n = sum(r[p].get("inverse_n", 0) for r in positives)
            stats.update(inverse_n=n, inverse_error=(
                sum(r[p].get("inverse_sum", 0) for r in positives)/n if n else None))
            stats["states"] = {k: dict(Counter(r["worlds"][k][p]["status"] for r in runs))
                               for k in KINDS}
        total[p] = stats
    total["error"] = {m: float(np.mean([r["error"][m] for r in positives]))
                      for m in positives[0]["error"]}
    total["followup"] = {k: dict(Counter(
        (r["worlds"][k]["followup"] or {}).get("status", "skipped") for r in runs))
                         for k in (*CAUSAL, STRESS)}
    total["all_triples"] = dict(exact=sum(r["all_triples"]["exact"] for r in positives),
                                n=sum(r["all_triples"]["n"] for r in positives),
                                error=float(np.mean([r["all_triples"]["error"] for r in positives])))
    total["persistent"] = dict(Counter(r["worlds"][STRESS]["persistent"]["status"] for r in runs))
    return total


def run(start):
    runs = [trial(seed) for seed in range(start, start+20)]
    return dict(summary=_summary(runs), paired=runs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int, choices=(8100, 8200))
    print(json.dumps(run(parser.parse_args().start), allow_nan=False, separators=(",", ":")))
