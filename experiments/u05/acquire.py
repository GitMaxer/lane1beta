"""Preregistered comparison. The only answer channel during search is measure()."""
from collections import Counter
import json
from itertools import permutations
import numpy as np
from hkb.bridges import balance
from hkb.core import digest
from hkb.frontier import Source, Frontier, Search, outcome
from hkb.partition import PartitionBook
from hkb.topology import resolve
from .worlds import corpora, control

BUDGETS = (0, 8, 16, 32)
SEEDS = tuple(range(5100, 5112))
POLICIES = Search.policies


def trial(f, policy, seed, measure):
    search = Search(f, policy, BUDGETS[-1], seed)
    revisions = [f.initial]
    focused = [0]
    count = 0
    while (q := search.ask()) is not None:
        count += int(q.rule is not None)
        search.observe(q, measure(q.side, q.row))
        if q.step+1 in BUDGETS:
            revisions.append(search.revision())
            focused.append(count)
    return revisions, focused


def coverage(f):
    result = []
    for i in f.deferred:
        gaps = f.gaps(i)
        state = ("absent" if any(g.coverage == "absent" for g in gaps) else
                 "partial" if any(g.coverage == "partial" for g in gaps) else "reachable")
        result.append(dict(rule=i, status=state, mixed=any(g.mixed for g in gaps),
                           need=[g.need for g in gaps], available=[g.available for g in gaps]))
    return result


def audit(f, prepared, truth, enabled):
    base, masks = prepared
    rules = f.book.rules

    def predict(active):
        return resolve(base, rules, active, masks)[0]

    pred = predict(enabled)
    stat = balance(predict(f.initial.active), pred, truth)
    scores = Counter(n=len(pred), errors=int((pred != truth).sum()), fixed=stat.fixed,
                     spoiled=stat.spoiled, changed=stat.changed)
    for i in enabled:
        if i not in f.nested:
            continue
        without = tuple(j for j in enabled if not set(rules[i].term) <= set(rules[j].term))
        effect = balance(predict(without), pred, truth)
        kind = "uncertain" if effect.changed < 8 else "confirmed" if effect.passed else "false"
        scores[kind] += 1
        scores["harmful"] += int(effect.fixed < effect.spoiled)
    return scores


def score(f, rev, focused, metrics):
    stats = metrics.copy()
    stats.update(questions=len(rev.measurements), directed=focused)
    for i in f.nested:
        state = outcome(rev.decision[i])
        stats["all_" + state] += 1
        if outcome(f.initial.decision[i]) != state:
            stats["transitions"] += 1
        if i in f.deferred:
            stats[state] += 1
            if state in ("active", "rejected"):
                stats["resolved"] += 1
    return stats


def experiment(f, measure, prepare_test, truth):
    # No test features, counters or predictions enter acquisition.
    trials = {p: [trial(f, p, k, measure) for k in SEEDS] for p in POLICIES}
    prepared = prepare_test()
    scores, trace, cache = {}, [], {}
    for p, runs in trials.items():
        scores[p] = []
        for revs, focused in runs:
            row = []
            for rev, n in zip(revs, focused, strict=True):
                if rev.active not in cache:
                    cache[rev.active] = audit(f, prepared, truth, rev.active)
                row.append(score(f, rev, n, cache[rev.active]))
            scores[p].append(row)
            trace.append([p, revs[-1].measurements, [r.active for r in revs], row])
    return scores, digest(trace)


KEYS = ("questions directed resolved active rejected few blocked all_active all_rejected "
        "all_few all_blocked transitions n errors fixed spoiled changed confirmed false "
        "harmful uncertain").split()


def summarize(trials):
    out = {}
    for p in POLICIES:
        by_seed = []
        for j in range(len(SEEDS)):
            sums = [Counter() for _ in BUDGETS]
            for results in trials:
                for total, stats in zip(sums, results[p][j], strict=True):
                    total.update(stats)
            by_seed.append(sums)
        means = [{k: sum(row[i][k] for row in by_seed)/len(SEEDS) for k in KEYS}
                 for i in range(len(BUDGETS))]
        for row in means:
            row["cost"] = row["questions"]/row["resolved"] if row["resolved"] else None
        out[p] = dict(mean=means,
                      at16=[[row[2][k] for k in ("resolved", "active", "false", "errors")]
                            for row in by_seed])
    return out


def evaluate(study, dev, pools, labels):
    traces, groups, details, checks = [], [], [], Counter()
    coverage_stats = Counter()
    for name, train in dev.items():
        book = PartitionBook(study.world, train, study.core)
        if not any(r.depth > 1 for r in book.rules):
            continue
        sources = {k: Source(book, study.world, panel, pools[k])
                   for k, panel in dev.items() if k != name}
        tests = {}
        for witness, target in permutations(sources, 2):
            if target not in study.destinations:
                continue
            f = Frontier(sources[witness], sources[target])
            for i in f.nested:
                d = f.initial.decision[i]
                checks[d.state.split("_")[0] + "_" + outcome(d)] += 1
            gaps = coverage(f)
            coverage_stats.update(g["status"] for g in gaps)
            coverage_stats["mixed"] += sum(g["mixed"] for g in gaps)

            def measure(side, index):
                return labels[(witness, target)[side]][index]

            def prepare_test():
                if target not in tests:
                    tests[target] = f._prepare_test(study.world, study.destinations[target][1])
                return tests[target]

            scores, trace = experiment(f, measure, prepare_test, study.truth[target])
            traces.append(trace)
            triple = [name, witness, target]
            groups.append((triple, scores))
            details.append([triple, gaps, [[sum(r[2][k] for r in scores[p])
                                             for k in ("resolved", "active", "errors", "false")]
                                            for p in POLICIES]])
    distinct = [r for t, r in groups if not {"es_ancora", "ca_ancora"} <= set(t)]
    return dict(triples=len(groups), checks=checks, coverage=coverage_stats,
                totals=summarize([r for t, r in groups]), without_both_ancora=summarize(distinct),
                distinct_triples=len(distinct), details=details, trace=digest(traces),
                sizes={k: [len(pool.queries), len(study.truth.get(k, ()))] for k, pool in pools.items()})


def run():
    data = evaluate(*corpora())
    assert data["triples"] == 140
    assert data["checks"] == dict(witness_few=151, local_few=26, witness_rejected=46,
                                  local_rejected=12, blocked_blocked=3)
    return dict(budgets=BUDGETS, seeds=SEEDS, policies=POLICIES, ud=data)


def controls():
    return {mode: evaluate(*control(mode)) for mode in ("true", "reversed", "absent", "mixed")}


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
