"""Equal total measurement cost. Replayed failures and fresh targets reported separately."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from hkb.audit import SeparateAudit, supported, tail
from hkb.core import digest
from hkb.frontier import Source, Frontier, Search
from hkb.partition import PartitionBook
from ..u05.acquire import audit
from ..u05.worlds import UD, BASE, EXTRA, TARGETS, blocks05, panels

FRESH = ("nl_alpino", "pt_gsd", "sk_snk", "sv_talbanken")
PIN = "eadd0b19db25827cf182ab97f0830e7a95c058810a4d84bf7f65349fbb90a03d"
BUDGETS = {16: 2, 32: 8}
METRICS = ("questions n errors fixed spoiled changed confirmed false uncertain harmful "
           "admitted proposed verified deferred weak").split()


def dataset(extra=False):
    blocks = blocks05()
    path = UD.with_name("ud06.csv")
    if sha256(path.read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected data")
    with path.open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            key = r["domain"], r["split"]
            values = tuple(None if r[k] == "_" else r[k] for k in BASE+EXTRA)
            blocks.setdefault(key, []).extend(
                [(values, ("VO", "OV").index(r["order"]))]*int(r["count"]))
    targets = TARGETS + FRESH
    if extra:
        path = UD.with_name("ud06extra.csv")
        if sha256(path.read_bytes()).hexdigest() != "44cbb7173762dd0f062174f8be385a95b25e31ac2bbe13acde5a65a810c96732":
            raise ValueError("unexpected extra test")
        with path.open(encoding="utf-8") as file:
            for r in csv.DictReader(file):
                values = tuple(None if r[k] == "_" else r[k] for k in BASE+EXTRA)
                blocks.setdefault((r["domain"], "test"), []).extend(
                    [(values, ("VO", "OV").index(r["order"]))]*int(r["count"]))
        targets += ("es_ancora", "fr_gsd")
    return panels(BASE+EXTRA, len(BASE), ("VO", "OV"), blocks, "es_ancora", "fr_gsd",
                  targets, "order")


def trials(f, budget, seed, measure):
    old = Search(f, "directed", budget, seed)
    while (q := old.ask()) is not None:
        old.observe(q, measure(q.side, q.row))
    yield "guard05", f.guard_roots(old.revision())
    plan = SeparateAudit(f, BUDGETS[budget], seed)
    for policy in ("directed", "random", "entropy"):
        logs = plan.collect(policy, budget, seed, measure)
        if policy == "directed":
            yield "split", plan.review(*logs, strict=False)
        yield policy, plan.review(*logs)


def totals(rows):
    by_seed = defaultdict(Counter)
    for seed, row in rows:
        by_seed[seed].update(row)
    result = {k: sum(c[k] for c in by_seed.values())/len(by_seed) for k in METRICS}
    result["at_seed"] = [[k, c["errors"], c["confirmed"], c["false"], c["harmful"]]
                         for k, c in sorted(by_seed.items())]
    return result


def summarize(rows, targets):
    return {str(budget): {policy: totals([(seed, row) for target, seed, row in entries
                                          if target in targets])
                          for (b, policy), entries in rows.items() if b == budget}
            for budget in BUDGETS}


def run():
    study, dev, pools, labels = dataset()
    rows, counts, trace, failures = defaultdict(list), Counter(), [], []
    regression = {}
    for name in ("es_ancora", "fr_gsd", "es_gsd"):
        book = PartitionBook(study.world, dev[name], study.core)
        sources = {k: Source(book, study.world, p, pools[k]) for k, p in dev.items() if k != name}
        tests = {}
        for witness in sources:
            if witness in FRESH:
                continue
            for target in TARGETS+FRESH:
                if target in (name, witness):
                    continue
                edge = name, witness, target
                old = target in TARGETS
                counts["old" if old else "fresh"] += 1
                f = Frontier(sources[witness], sources[target])

                def measure(side, index):
                    return labels[(witness, target)[side]][index]

                start = 5100 if old else 6100
                frozen = [(b, seed, p, dep) for b in BUDGETS for seed in range(start, start+12)
                          for p, dep in trials(f, b, seed, measure)]
                # No test access in trials or SeparateAudit. Fixed target features
                # only reused where all corpora have disjoint subject prefixes.
                if target not in tests:
                    tests[target] = f._prepare_test(study.world, study.destinations[target][1])
                cache = {}
                for budget, seed, policy, dep in frozen:
                    rev, proposed = dep.applied, dep.proposed
                    if rev.active not in cache:
                        cache[rev.active] = audit(f, tests[target], study.truth[target], rev.active)
                    metrics = cache[rev.active].copy()
                    metrics.update(questions=len(proposed.measurements),
                                   admitted=sum(i in f.nested for i in rev.active),
                                   proposed=sum(i in f.nested for i in proposed.active),
                                   verified=int(dep.roots == "verified"),
                                   deferred=int(dep.roots in ("deferred", "added", "removed", "replaced")),
                                   weak=sum(d.state == "uncertain" for d in proposed.decision))
                    assert metrics["questions"] == budget
                    assert metrics["admitted"] == sum(metrics[k] for k in
                                                      ("confirmed", "uncertain", "false"))
                    rows[budget, policy].append((target, seed, metrics))
                    trace.append(digest([edge, seed, budget, policy, proposed.key, rev.active, metrics]))
                    if metrics["false"]:
                        failures.append([*edge, budget, seed, policy, rev.active])
                    if (edge == ("fr_gsd", "es_gsd", "ro_rrt") and seed == 5109 and budget == 16):
                        d = proposed.decision[1]
                        regression[policy] = dict(active=rev.active, state=d.state, false=metrics["false"])
                        if policy == "guard05":
                            assert d.state == "active" and metrics["false"] == 1
                            regression["identical_answers"] = dict(
                                witness=vars(d.witness), local=vars(d.local),
                                tails=[tail(v.changed, v.fixed) for v in (d.witness, d.local)],
                                eligible=all(supported(v) for v in (d.witness, d.local)))
    assert counts == {"old": 140, "fresh": 96}
    primary = summarize(rows, TARGETS)
    assert primary["16"]["guard05"]["errors"] == 39480
    return dict(counts=counts, old=primary, fresh=summarize(rows, FRESH),
                domains={t: summarize(rows, (t,))["16"] for t in FRESH}, failures=failures,
                sizes={t: [len(dev[t].queries), len(pools[t].queries), len(study.truth[t])]
                       for t in FRESH}, regression=regression, trace=digest(trace))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
