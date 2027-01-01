"""Exploratory residual admission, predeclared additional seeds and matched controls."""
from dataclasses import asdict
import json
import numpy as np
from hkb.core import digest
from hkb.partition import PartitionBook
from hkb.topology import LawBook
from .worlds import corpora, synthetic, ORIGINAL, FRESH, SCENARIOS, SEEDS

ADDITIONAL = tuple(range(4211, 4231))


def evaluate(s, *, detail=False):
    args = s.world, s.train, s.core
    models = dict(primary=LawBook(*args), strict=PartitionBook(*args, provisional=False),
                  depth2=PartitionBook(*args, depth=2), depth3=PartitionBook(*args))
    result = {}
    for key, (dev, test) in s.destinations.items():
        scores, trace, active = {}, [], {}
        for name, book in models.items():
            edition = book.validate(s.world, s.witness, dev)
            pred, conflict = book.predict(s.world, test, edition)
            scores[name] = int((pred == s.truth[key]).sum())
            active[name] = list(edition.active)
            trace.append((edition.key, pred.tolist(), conflict.tolist()))
        row = dict(n=len(pred), correct=scores, active=active, trace=digest(trace))
        if detail:
            row["rules"] = [[v for j, v in r.term] for r in book.rules]
            row["checks"] = [asdict(d) for d in edition.decision]
            row["suspended"] = {}
            for i in edition.active:
                alternative = book.suspend(edition, i, "follow-up")
                row["suspended"][str(i)] = alternative.active
            np.testing.assert_array_equal(pred, book.predict(s.world, test, edition)[0])
        result[key] = row
    return result


def summarize(rows):
    a = [r["correct"] for r in rows]
    return dict(n=sum(r["n"] for r in rows), correct={k: sum(x[k] for x in a) for k in a[0]},
                activated=sum(bool(r["active"]["depth3"]) for r in rows),
                better=sum(r["depth3"] > r["depth2"] for r in a),
                worse=sum(r["depth3"] < r["depth2"] for r in a))


def run():
    ud = evaluate(corpora(), detail=True)
    old, new, summary = {}, {}, {}
    for case in SCENARIOS:
        old[case] = [evaluate(synthetic(k, case), detail=True)["C"] for k in SEEDS]
        new[case] = [evaluate(synthetic(k, case))["C"] for k in ADDITIONAL]
        summary[case] = dict(original=summarize(old[case]), additional=summarize(new[case]))
    return dict(ud=ud, fresh=summarize([ud[k] for k in FRESH]),
                original=summarize([ud[k] for k in ORIGINAL]), summary=summary,
                initial=old, additional=new, seeds=ADDITIONAL)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
