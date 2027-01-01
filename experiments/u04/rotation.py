"""Exploratory source rotation. All eligible triples, no selection by test score."""
from collections import Counter
import json
from itertools import permutations
import numpy as np
from hkb.bridges import Origin
from hkb.topology import resolve
from hkb.core import digest
from hkb.partition import PartitionBook
from .worlds import corpora


def summarize(rows):
    return dict(triples=len(rows), correct=[sum(r[3][i] for r in rows) for i in range(3)],
                active=[sum(r[4][i] == i+1 for r in rows) for i in range(3)],
                better=[sum(r[3][i] > r[3][i-1] for r in rows) for i in (1, 2)],
                worse=[sum(r[3][i] < r[3][i-1] for r in rows) for i in (1, 2)])


def run(*, cached=True):
    study = corpora()
    dev = {"es_ancora": study.train, "fr_gsd": study.witness,
           **{k: p[0] for k, p in study.destinations.items()}}
    origins = {k: Origin.observed(study.world, panel) for k, panel in dev.items()}
    for a, b in permutations(origins.values(), 2):
        if not a.independent(b):
            raise ValueError("non-independent corpora")
    rows, trace, terms = [], [], {}
    reasons = {str(d): Counter() for d in (1, 2, 3)}
    for source, train in dev.items():
        books = [PartitionBook(study.world, train, study.core, depth=d) for d in (1, 2, 3)]
        terms[source] = [[r.label, [v for _, v in r.term]] for r in books[-1].rules]
        # Reuse the same verified immutable dev panels across all ordered pairs.
        # The direct route below also permits a byte-for-byte reference replay.
        fit, blind = {}, {}
        if cached:
            for book in books:
                for k, panel in dev.items():
                    book._check(study.world, panel)
                    fit[book, k] = (*book._prepare(panel), np.array(panel.labels))
        for witness, target in permutations([k for k in dev if k != source], 2):
            if target not in study.destinations:
                continue
            test = study.destinations[target][1]
            correct, depths = [], []
            for book in books:
                if cached:
                    version = book._review((origins[witness], origins[target]),
                                           (book._training, fit[book, witness], fit[book, target]))
                    if (book, target) not in blind:
                        blind[book, target] = book._blind(study.world, test, version)
                    base, masks = blind[book, target]
                    if any(q.subject in version.witness.subjects for q in test.queries):
                        raise ValueError("test and witness overlap")
                    guess, conflict = resolve(base, book.rules, version.active, masks)
                else:
                    version = book.validate(study.world, dev[witness], dev[target])
                    guess, conflict = book.predict(study.world, test, version)
                if book is books[-1]:
                    for rule, check in zip(book.rules, version.decision):
                        stage = check.state.split("_")[0]
                        if stage in ("training", "witness", "local"):
                            stat = getattr(check, stage)
                            stage += "_few" if stat.changed < 8 else "_quality"
                        reasons[str(rule.depth)][stage] += 1
                trace.append(digest([version.key, guess.tolist(), conflict.tolist()]))
                correct.append(int((guess == study.truth[target]).sum()))
                depths.append(max((book.rules[j].depth for j in version.active), default=0))
            rows.append([source, witness, target, correct, depths])
    by_target = {k: summarize([r for r in rows if r[2] == k]) for k in study.destinations}
    assert len(rows) == 392 and all(s["triples"] == 56 for s in by_target.values())
    return dict(by_target=by_target, pooled=summarize(rows), rows=rows,
                terms=terms, trace=digest(trace), states=reasons)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
