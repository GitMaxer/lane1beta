"""Simulate bounded choice among witness-supported hypotheses without test feedback."""
from collections import Counter
import json
import numpy as np
from hkb import Extension, ContextReader
from hkb.core import digest
from hkb.topology import LawBook
from hkb.value import Candidates, Research
from .worlds import corpora, hide_local, ORIGINAL, FRESH

BUDGETS = (0, 4, 8, 16, 32)
ORDERS = tuple(range(4100, 4124))


def committee(study):
    args = study.world, study.train, study.core
    book = LawBook(*args)
    old = {"axis": Extension(*args)}
    for method in ("uniform", "linear", "adaptive"):
        old[method] = ContextReader(*args, method=method)
    replicated = {k: m for k, m in old.items() if m._validate(study.witness).passed}
    edition = book.validate(study.world, study.witness)

    def proposals(panel):
        rows = {f"d{depth}": book.compare(study.world, panel, edition, depth=depth)[0]
                for depth in range(4)}
        for name, model in replicated.items():
            rows[name] = model._predict(panel, "extended")
        return rows

    return proposals


def query(pool, world, policy, seed, measure):
    session = Research(pool, BUDGETS[-1], seed, policy)
    winners = [session.winner]
    while (q := session.ask()) is not None:
        session.observe(world, q, measure(q))
        if q.step+1 in BUDGETS:
            winners.append(session.winner)
    trace = [(r.index, label, r.gain) for r, label in session.history]
    return winners, trace


def experiment(study, hidden, predict, key):
    dev, test = hidden.destinations[key]
    assert not dev.labels and not test.labels
    pool = Candidates(hidden.world, dev, predict(dev))
    measured = study.destinations[key][0]

    def oracle(q):
        assert q.query == measured.queries[q.index]
        return q.query.candidates[measured.labels[q.index]]

    runs = {policy: [query(pool, hidden.world, policy, seed, oracle) for seed in ORDERS]
            for policy in Research.policies}
    # Evaluate policies only after all choices have been frozen.
    preds = predict(test)
    truth = study.truth[key]
    correct = {k: int((preds[k] == truth).sum()) for k in pool.names}
    result = {}
    for policy, trials in runs.items():
        scores = np.array([[correct[w] for w in answers] for answers, _ in trials])
        result[policy] = dict(mean=scores.mean(0).tolist(), at16=scores[:, 3].tolist(),
                              choices=dict(Counter(a[3] for a, _ in trials)), trace=digest(trials))
    return dict(n=len(truth), dev=len(dev.queries), correct=correct, policies=result,
                pool=pool.key, distinct_patterns=len(pool.channel))


def summarize(rows):
    results = {}
    for k in Research.policies:
        by_order = np.sum([r["policies"][k]["at16"] for r in rows], axis=0)
        means = np.sum([r["policies"][k]["mean"] for r in rows], axis=0)
        results[k] = dict(mean=means.tolist(), min16=int(by_order.min()),
                          max16=int(by_order.max()), sd16=float(by_order.std()))
    return dict(n=sum(r["n"] for r in rows), results=results)


def run():
    study = corpora()
    hidden = hide_local(study)
    predict = committee(hidden)
    domains = {k: experiment(study, hidden, predict, k) for k in study.destinations}
    return dict(budgets=BUDGETS, domains=domains,
                original=summarize([domains[k] for k in ORIGINAL]),
                fresh=summarize([domains[k] for k in FRESH]))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
