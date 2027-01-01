"""Matched full-dev comparisons, with explicit structural and depth ablations."""
from dataclasses import asdict
import json
import numpy as np
from hkb import Extension, ContextReader
from hkb.core import digest
from hkb.topology import LawBook
from ..u03.growth import stats
from .worlds import corpora, synthetic, ORIGINAL, FRESH, SCENARIOS, SEEDS


def evaluate(study):
    world = study.world
    book = LawBook(world, study.train, study.core)
    previous = {"axis03": Extension(world, study.train, study.core),
                "uniform03": ContextReader(world, study.train, study.core, method="uniform")}
    rules = [dict(id=i, term=[v for j, v in r.term], label=book.view.classes[r.label],
                  parents=r.parents, support=r.support, fit=asdict(r.fit),
                  local_axes=len(r.coordinates)) for i, r in enumerate(book.rules)]
    result = dict(rules=rules, contacts=[asdict(c) for c in book.contacts],
                  book=book.key, observed=len(world.facts), destinations={})
    for key, (dev, test) in study.destinations.items():
        edition = book.validate(world, study.witness, dev)
        pred = {f"d{depth}": book.compare(world, test, edition, depth=depth)[0]
                for depth in range(3)}
        pred["no_join"] = book.compare(world, test, edition, junctions=False)[0]
        pred["d3"], conflicts = book.predict(world, test, edition)
        for k, model in previous.items():
            gate = model.validate(world, study.witness, dev)
            pred[k] = model.predict(test, gate)
            np.testing.assert_array_equal(pred["d0"], model.ablation(test, gate, "base"))
        y = study.truth[key]
        entries = {k: stats(pred["d0"], v, y) for k, v in pred.items()}
        joint = {}
        for j, contact in enumerate(book.contacts):
            terms = [book.rules[t].term for t in (contact.left, contact.right)]
            both = np.array([all(row[t] == v for term in terms for t, v in term)
                             for row in test.records])
            joint[str(j)] = [int(both.sum()), int((pred["no_join"][both] == y[both]).sum()),
                             int((pred["d3"][both] == y[both]).sum())]
        revoked = {}
        for i in edition.active:
            fork = book.suspend(edition, i, "ablation")
            out = book.predict(world, test, fork)[0]
            revoked[str(i)] = dict(active=fork.active, correct=int((out == y).sum()))
        np.testing.assert_array_equal(book.predict(world, test, edition)[0], pred["d3"])
        result["destinations"][key] = dict(
            n=len(y), dev=len(dev.queries), active=edition.active, conflicts=int(conflicts.sum()),
            decisions=[asdict(d) for d in edition.decision], scores=entries, joint=joint,
            suspended=revoked, trace=digest([edition.key, {k: v.tolist() for k, v in pred.items()}]))
    return result


def total(rows):
    methods = rows[0]["scores"]
    return dict(n=sum(r["n"] for r in rows),
                correct={m: sum(r["scores"][m]["correct"] for r in rows) for m in methods},
                fixed=sum(r["scores"]["d3"]["fixed"] for r in rows),
                spoiled=sum(r["scores"]["d3"]["spoiled"] for r in rows))


def run():
    ud = evaluate(corpora())
    syn = {str(seed): {case: evaluate(synthetic(seed, case)) for case in SCENARIOS}
           for seed in SEEDS}
    summary = {k: total([ud["destinations"][lang] for lang in langs])
               for k, langs in (("original", ORIGINAL), ("fresh", FRESH))}
    for case in SCENARIOS:
        summary[case] = total([r[case]["destinations"]["C"] for r in syn.values()])
    return dict(summary=summary, ud=ud, synthetic=syn)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
