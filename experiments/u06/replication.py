"""One-shot confirmation on cases not seen by either channel."""
from collections import Counter, defaultdict
import json
from hkb.audit import SeparateAudit, replicate
from hkb.core import digest
from hkb.frontier import Source, Frontier
from hkb.partition import PartitionBook
from ..u05.acquire import audit
from .separate import BUDGETS, FRESH, TARGETS, dataset, totals

EXTRA = ("es_ancora", "fr_gsd")


def trial(f, b, seed, measure):
    plan = SeparateAudit(f, BUDGETS[b], seed)
    full = plan.review(*plan.collect("directed", b, seed, measure))
    logs = plan.collect("directed", b-5, seed, measure)
    early, replicated, checks = replicate(plan, *logs, seed, measure)
    return (("full", full.applied, b, full.proposed.key),
            ("early", early.applied, b-5, early.proposed.key),
            ("replicated", replicated, b-5+len(checks), digest([early.proposed.key, checks])))


def run():
    study, dev, pools, labels = dataset(extra=True)
    stats, counts, trace = defaultdict(list), Counter(), []
    for name in ("es_ancora", "fr_gsd", "es_gsd"):
        book = PartitionBook(study.world, dev[name], study.core)
        sources = {k: Source(book, study.world, p, pools[k]) for k, p in dev.items() if k != name}
        tests = {}
        for witness in sources:
            if witness in FRESH:
                continue
            for target in TARGETS+FRESH+EXTRA:
                if target in (name, witness):
                    continue
                group, start = (("old", 5100) if target in TARGETS else
                                ("fresh", 6100) if target in FRESH else ("extra", 6300))
                counts[group] += 1
                f = Frontier(sources[witness], sources[target])

                def measure(side, index):
                    return labels[(witness, target)[side]][index]

                frozen = [(b, seed, *result) for seed in range(start, start+12)
                          for b in BUDGETS for result in trial(f, b, seed, measure)]
                if target not in tests:
                    tests[target] = f._prepare_test(study.world, study.destinations[target][1])
                cache = {}
                for budget, seed, method, rev, price, key in frozen:
                    if rev.active not in cache:
                        cache[rev.active] = audit(f, tests[target], study.truth[target], rev.active)
                    row = cache[rev.active].copy()
                    row.update(questions=price, admitted=sum(i in f.nested for i in rev.active))
                    stats[group, budget, method].append((seed, row))
                    trace.append(digest([name, witness, target, seed, budget, method, key,
                                         rev.active, row]))
    assert counts == {"old": 140, "fresh": 96, "extra": 28}
    summary = {}
    for (group, b, method), trials in stats.items():
        row = totals(trials)
        for k in ("verified", "proposed", "weak", "deferred"):
            del row[k]
        row["baseline"] = row["errors"]+row["fixed"]-row["spoiled"]
        summary.setdefault(group, {}).setdefault(str(b), {})[method] = row
    return dict(counts=counts, sizes={k: len(study.truth[k]) for k in EXTRA},
                summary=summary, trace=digest(trace))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
