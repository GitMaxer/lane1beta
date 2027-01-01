"""Competing explanations, dictionary ablations and identical-input controls."""
from collections import Counter
import json
import numpy as np
from hkb.timeline import inquire
from .lab import Lab, KINDS

METHODS = {"frozen": {"depth": 0}, "polynomial": {"depth": 2}, "first": {"policy": "first"},
           "random": {"policy": "random"}, "active": {}}


def _process(w, **kw):
    d = inquire(w.schedule, w.read, seed=w.seed, **kw)
    return d, dict(status=d.status, growth=d.search.family if d.search else None,
                   rivals=len(d.search.alternatives) if d.search else 0,
                   question=d.question, cost=sum(r[3] for r in d.trace),
                   bias=bool(d.shared_bias), exact=w.correct(d))


def _positive(seed, kind):
    w = Lab(seed, kind)
    decisions = {m: _process(w, **kw) for m, kw in METHODS.items()}
    # All experiments end before test answers are generated.
    x, y = w.hidden()
    rows = {}
    for method, (d, record) in decisions.items():
        prediction = d.forecast(x) if d.accepted else np.zeros_like(y)
        rows[method] = dict(record, mae=float(np.mean(abs(prediction-y))))
    active = decisions["active"][0]
    instant = (active.instant[0]+x@active.instant[1:]) if active.instant else np.zeros_like(y)
    return dict(models=rows, baseline=float(np.mean(abs(y))), instant=float(np.mean(abs(y-instant))),
                surprises=active.surprises, growth=active.search.trials if active.search else (),
                errors=active.errors, checks=active.audit_errors)


def trial(seed):
    worlds = {k: _positive(seed, k) for k in KINDS}
    controls = {}
    for fault in ("alias", "shift", "noise", "common", "threshold"):
        w = Lab(seed, "product", fault=fault)
        controls[fault] = _process(w)[1]
    # The same apparent product can be either a real effect or a measurement error.
    # "exact" here includes the absence of the spurious nonlinear term.
    for name, fault, reversal, bypass in (
            ("unsigned", "pickup", False, False), ("pickup", "pickup", True, False),
            ("upstream", "upstream", True, False), ("bypass", "upstream", True, True),
            ("clean_bypass", None, True, True)):
        w = Lab(seed, "linear", fault=fault, reversal=reversal, bypass=bypass)
        controls[name] = _process(w)[1]
    return dict(seed=seed, worlds=worlds, controls=controls)


def stats(batch):
    return dict(exact=sum(r["exact"] for r in batch),
                wrong=sum(r["status"] == "conditional" and not r["exact"] for r in batch),
                status=dict(Counter(r["status"] for r in batch)),
                questions=sum(r["question"] is not None for r in batch),
                cost=sum(r["cost"] for r in batch), bias=sum(r["bias"] for r in batch))


def run(start):
    rows = [trial(seed) for seed in range(start, start+12)]
    positive = [w for row in rows for w in row["worlds"].values()]
    methods = {}
    for method in METHODS:
        records = [r["models"][method] for r in positive]
        methods[method] = dict(stats(records), mae=float(np.mean([r["mae"] for r in records])))
    summary = dict(methods=methods, baseline=float(np.mean([r["baseline"] for r in positive])),
                   instant=float(np.mean([r["instant"] for r in positive])),
                   controls={k: stats([r["controls"][k] for r in rows]) for k in rows[0]["controls"]})
    return dict(summary=summary, paired=rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int, choices=(10100, 10200))
    print(json.dumps(run(parser.parse_args().start), allow_nan=False, separators=(",", ":")))
