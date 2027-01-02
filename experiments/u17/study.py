"""Paired comparisons at equal allocated measurement budgets."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from hkb import LivingBook, setting
from hkb.experimental import TargetReadings
from hkb.temporal import rms
from .worlds import Lab, KINDS

ROOT = Path(__file__).resolve().parents[2]/"evidence"/"u17"


def save(name, value):
    (ROOT/(name+".json")).write_text(json.dumps(value, allow_nan=False, separators=(",", ":"))+"\n",
                                    encoding="utf-8")
    print(json.dumps(value["summary"], indent=2))


def interval(values):
    values = np.asarray(values, dtype=float)
    means = np.random.default_rng(17).choice(values, (4000, len(values))).mean(axis=1)
    return [float(values.mean()), *np.quantile(means, [.025, .975]).tolist()]


def research(lab, *, book=None, select_targets=False, **options):
    book = book or LivingBook()
    if select_targets:
        def target(request):
            return TargetReadings(lab.setup, request.rows, lab.source("chosen", 3),
                                  tuple(lab.goal(request.rows).tolist()))
        axis = tuple(setting(i, 0) for i in range(16 if lab.short else 64))
        opening = lab.read(axis, "opening"), target
    else:
        opening = lab.opening()
    job = book.research(*opening, lab.menu, lab.measure, **options)
    log = dict(rank=job.rank, state=job.reason, request=job.request,
               questions=[q.purpose for q in job.questions],
               probes=[q.rows[0][:2] for q in job.questions if q.purpose=="separate_laws"],
               extensions=job.extensions, alternatives=[len(g) for g in job.remaining])
    for q in job.questions:
        if q.purpose == "continuation_check":
            log["horizon"] = [p[0] for p in q.rows]
    if select_targets:
        log["selected"] = [q.rows for q in job.questions if q.purpose == "target_calibration"]
    if job.graph is not None:
        graph = job.graph
        edges = np.asarray(graph.edges)
        total = np.asarray(graph.total)-np.eye(len(graph.names))
        direct = abs(edges) >= .015
        indirect = abs(total) >= .015
        log.update(edges=graph.edges, names=graph.names,
                   direct_correct=bool(np.array_equal(direct, lab.edges != 0)),
                   total_correct=bool(np.array_equal(indirect, lab.edges != 0)),
                   direct_false=int(np.sum(direct & (lab.edges == 0))),
                   total_false=int(np.sum(indirect & (lab.edges == 0))))
    if job.theory is None:
        return log, None
    model = job.theory
    log["operators"] = [[len(k.shift.step), k.stride if k.source else 0] for k in model.kernels]
    ruling = model.audit(*lab.audits())
    log["max_audit"] = max(map(max, ruling.errors))
    if not ruling.passed:
        log.update(state="audit_failed", request="replicate_independently")
        return log, None
    log.update(state="issued")
    book.register(ruling)
    return log, ruling


def score(lab, sessions):
    groups = [lab.future, lab.counter]
    forecasts = {name: [r.model.predict(rows)[1] if r else np.zeros(len(rows)) for rows in groups]
                 for name, (_, r) in sessions.items()}
    hidden = [lab.goal(rows) for rows in groups]
    result = {}
    for key, (log, ruling) in sessions.items():
        errors = [rms(pred-actual) for pred, actual in zip(forecasts[key], hidden)]
        result[key] = dict(log, natural=errors[0], forced=errors[1],
                           success=ruling is not None and max(errors) <= .03)
    return result


def summarize(records):
    return dict(n=len(records), issued=sum(t["state"] == "issued" for t in records),
                success=sum(t["success"] for t in records),
                natural_rms=rms([t["natural"] for t in records]),
                forced_rms=rms([t["forced"] for t in records]),
                probes=sum(len(t["probes"]) for t in records),
                extensions=sum(bool(t["extensions"]) for t in records),
                states=dict(Counter(t["state"] for t in records)))


def run():
    rows = []
    scenarios = ((1, "chain"), (2, "chain"), *((3, kind) for kind in KINDS))
    for seed in range(17000, 17016):
        for rank, kind in scenarios:
            lab = Lab(seed, rank, kind)
            sessions = {"active": research(lab),
                        "random": research(lab, rng=np.random.default_rng(seed))}
            rows.append(dict(seed=seed, rank=rank, kind=kind, truth=lab.edges.tolist(),
                             runs=score(lab, sessions)))
    logs = [r["runs"]["active"] for r in rows]
    summary = {k: summarize([r["runs"][k] for r in rows]) for k in ("active", "random")}
    summary["rank_correct"] = sum(r["runs"]["active"]["rank"] == r["rank"] for r in rows)
    for k in ("direct_correct", "total_correct", "direct_false", "total_false"):
        summary[k] = sum(t.get(k, 0) for t in logs)
    summary["delta"] = interval([np.mean([int(t["runs"]["active"]["success"])
        -int(t["runs"]["random"]["success"]) for t in rows if t["seed"] == seed])
        for seed in range(17000, 17016)])
    return dict(summary=summary, paired=rows, price_per_method=1532*len(rows))


if __name__ == "__main__":
    save("study", run())
