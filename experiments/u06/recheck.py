"""Post-hoc attribution. Give each already frozen full run up to five extra labels."""
from collections import Counter, defaultdict
import json
from hkb.audit import SeparateAudit, replicate
from hkb.frontier import Source, Frontier
from hkb.bridges import balance
from hkb.partition import PartitionBook
from hkb.topology import resolve
from ..u05.acquire import audit
from .separate import TARGETS, FRESH, dataset
from .replication import EXTRA


def run():
    study, dev, pools, labels = dataset(extra=True)
    stats, challenged, roots = defaultdict(Counter), [], defaultdict(Counter)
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
                f = Frontier(sources[witness], sources[target])

                def measure(side, index):
                    return labels[(witness, target)[side]][index]

                cache = {}
                for seed in range(start, start+12):
                    plan = SeparateAudit(f, 8, seed)
                    trial = plan.collect("directed", 32, seed, measure)
                    original, result, checks = replicate(plan, *trial, seed, measure)
                    if target not in tests:
                        tests[target] = f._prepare_test(study.world, study.destinations[target][1])
                    before = original.applied
                    if original.roots == "verified":
                        # Isolate the root-set change by suppressing children on both sides.
                        base, masks = tests[target]
                        def broad(rev):
                            ids = [i for i in rev.active if book.rules[i].depth == 1]
                            return resolve(base, book.rules, ids, masks)[0]
                        effect = balance(broad(f.initial), broad(before), study.truth[target])
                        roots[group].update(count=1, fixed=effect.fixed, spoiled=effect.spoiled,
                                            held_out_pass=int(effect.passed),
                                            insufficient=int(effect.changed < 8),
                                            harmful=int(effect.fixed < effect.spoiled))
                    for rev in (before, result):
                        if rev.active not in cache:
                            cache[rev.active] = audit(f, tests[target], study.truth[target], rev.active)
                    old, new = cache[before.active], cache[result.active]
                    stats[group].update(extra=len(checks), runs=1)
                    for key in ("confirmed", "uncertain", "false", "harmful", "errors"):
                        stats[group]["before_"+key] += old[key]
                        stats[group]["after_"+key] += new[key]
                    if old["false"]:
                        base, masks = f.sources[1].blind
                        pred = resolve(base, book.rules, before.active, masks)[0]
                        challenged.append(dict(edge=(name, witness, target), seed=seed,
                                               used=len(checks), correct=sum(int(pred[j] == y)
                                               for _, j, y in checks), kept=result == before))
    return dict(totals=stats, challenged=challenged, root_changes=roots)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
