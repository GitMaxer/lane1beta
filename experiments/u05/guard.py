"""Exploratory root-stability audit. See U05_FOLLOWUP.md for the two extra tests."""
from collections import Counter, defaultdict
from itertools import permutations
import json
from hkb.core import digest
from hkb.frontier import Source, Search, Frontier
from hkb.partition import PartitionBook
from .worlds import corpora, TARGETS
from .acquire import POLICIES, SEEDS, audit

EXTRA = ("es_ancora", "fr_gsd")


def collect(f, policy, seed, measure):
    session = Search(f, policy, 16, seed)
    while (q := session.ask()) is not None:
        session.observe(q, measure(q.side, q.row))
    return f.guard_roots(session.revision())


def summarize(trials):
    groups = defaultdict(Counter)
    totals, trace = Counter(), []
    for edge, seed, roots, before, proposal, applied, depths, key in trials:
        groups[roots].update(triples=1, fixed=proposal["fixed"], spoiled=proposal["spoiled"])
        totals.update(n=before["n"], baseline=before["errors"], proposed=proposal["errors"],
                      applied=applied["errors"], fixed=applied["fixed"], spoiled=applied["spoiled"],
                      confirmed=applied["confirmed"], uncertain=applied["uncertain"],
                      false=applied["false"], harmful=applied["harmful"],
                      depth2=depths.count(2), depth3=depths.count(3), veto=int(roots != "same"))
        trace.append((edge, seed, roots, key, before, proposal, applied, depths))

    def mean(counter):
        return {k: v/len(SEEDS) for k, v in counter.items()}

    return dict(mean=mean(totals), by_root={k: mean(v) for k, v in groups.items()},
                trace=digest(trace))


def run():
    study, dev, pools, labels = corpora(TARGETS+EXTRA)
    rows = {p: [] for p in POLICIES}
    for name, train in dev.items():
        book = PartitionBook(study.world, train, study.core)
        if not any(r.depth > 1 for r in book.rules):
            continue
        sources = {k: Source(book, study.world, panel, pools[k])
                   for k, panel in dev.items() if k != name}
        tests = {}
        for witness, target in permutations(sources, 2):
            f = Frontier(sources[witness], sources[target])

            def measure(side, index):
                return labels[(witness, target)[side]][index]

            frozen = [(p, seed, collect(f, p, seed, measure)) for p in POLICIES for seed in SEEDS]
            if target not in tests:
                tests[target] = f._prepare_test(study.world, study.destinations[target][1])
            cache = {}

            def metrics(rev):
                if rev.active not in cache:
                    cache[rev.active] = audit(f, tests[target], study.truth[target], rev.active)
                return cache[rev.active]

            for p, seed, d in frozen:
                depths = tuple(book.rules[i].depth for i in d.applied.active)
                rows[p].append(((name, witness, target), seed, d.roots, metrics(f.initial),
                                metrics(d.proposed), metrics(d.applied), depths, d.proposed.key))

    def group(targets):
        return {p: summarize([r for r in trials if r[0][2] in targets]) for p, trials in rows.items()}

    return dict(primary=group(TARGETS), extra=group(EXTRA),
                targets={k: group((k,)) for k in TARGETS+EXTRA})


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
