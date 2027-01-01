"""Family-held-out WALS replay. No fitting on calibration or test labels."""
from math import comb
import json
import numpy as np
from hkb.core import digest
from hkb.multiscale import ActiveSearch, LocalAtlas
from ..u02.worlds import external

TASKS = ("83A", "85A", "86A", "88A", "89A", "90A")


def evaluate(role, fold):
    d = external(role, fold)
    classes = d.view.classes
    training = d.view.extract(d.world, d.train, training=True)
    test = d.view.extract(d.world, d.test)
    atlas = LocalAtlas(d.world, training, classes[2:])
    reading = atlas.read(test)
    bank = atlas.bank
    assert len(bank.entries) == sum(i >= 2 for i in training.labels)
    for entry, facts in zip(bank.entries, bank.resolve(d.world)):
        assert facts and all(f.obj == entry.value and f.subject == entry.subject for f in facts)
    n = len(d.test)
    budget = n//10
    scores = atlas.base.scores(test)
    entropy = -(reading.base * np.log(reading.base.clip(1e-12))).sum(1)
    rankings = {"entropy": entropy, "base": reading.base[:, 2:].sum(1),
                "static": reading.mixed[:, 2:].sum(1)}
    picks = {k: np.argsort(-v.round(12), kind="stable")[:budget] for k, v in rankings.items()}
    active = ActiveSearch(reading, budget)
    while (q := active.ask()) is not None:
        active.observe(d.world, q, d.test_labels[q.index])
    picks["active"] = np.array([q.index for q, _ in active.history], dtype=int)
    y = np.array([classes.index(s) for s in d.test_labels])
    y0 = scores.argmax(1)
    pairs = {"base": np.argsort(-scores, axis=1, kind="stable")[:, :2],
             "mixed": np.argsort(-reading.mixed, axis=1, kind="stable")[:, :2],
             "bank": reading.pair}
    support = np.array(reading.support)
    assert support[:, 0].min() > 0
    count = lambda mask: np.bincount(y[mask], minlength=len(classes)).tolist()
    result = dict(total=count(y >= 0), witnesses=len(bank.entries), budget=budget,
                  mean_support=support.mean(0).tolist(),
                  one={}, two={}, query={}, paired={}, trace=None)
    predictions = {"base": y0, "wide": reading.wide.argmax(1),
                   "narrow": reading.narrow.argmax(1), "mixed": reading.mixed.argmax(1)}
    for k, pred in predictions.items():
        result["one"][k] = count(y == pred)
        result["paired"][k] = [int(((y0 != y) & (pred == y)).sum()),
                               int(((y0 == y) & (pred != y)).sum())]
    for k, pair in pairs.items():
        result["two"][k] = count((pair == y[:, None]).any(1))
    for k, indices in picks.items():
        vals = y[indices]
        result["query"][k] = [int((vals >= 2).sum()), len(set(vals[vals >= 2]))]
    result["query"]["random"] = [budget*int((y >= 2).sum())/n,
                                  sum(1-comb(n-m, budget)/comb(n, budget)
                                      for m in result["total"][2:])]
    result["trace"] = digest([atlas.key, [i.tolist() for i in predictions.values()],
                              reading.pair.tolist(), [i.tolist() for i in picks.values()]])
    return result


def summarize(rows):
    def total(*keys):
        def get(r):
            for k in keys:
                r = r[k]
            return r
        return np.sum([get(r) for r in rows], axis=0)
    out = dict(n=int(total("total").sum()), rare=int(total("total")[2:].sum()),
               budget=int(total("budget")), witnesses=int(total("witnesses")),
               mean_support=(total("mean_support") / len(rows)).tolist())
    for name in ("one", "two", "paired", "query"):
        out[name] = {k: total(name, k).tolist() for k in rows[0][name]}
    out["total"] = total("total").tolist()
    out["macro"] = {k: float(np.mean(np.array(v)/total("total")))
                    for k, v in out["one"].items()}
    return out


def pooled(summaries):
    out = {k: sum(row[k] for row in summaries) for k in ("n", "rare", "budget", "witnesses")}
    for name in ("one", "two"):
        out[name] = {}
        for k in summaries[0][name]:
            vals = [row[name][k] for row in summaries]
            out[name][k] = [sum(sum(v) for v in vals), sum(sum(v[:2]) for v in vals),
                            sum(sum(v[2:]) for v in vals)]
    for name in ("paired", "query"):
        out[name] = {k: np.sum([row[name][k] for row in summaries], axis=0).tolist()
                     for k in summaries[0][name]}
    return out


def run():
    folds = {role: [evaluate(role, f) for f in range(5)] for role in TASKS}
    summary = {k: summarize(rows) for k, rows in folds.items()}
    return dict(folds=folds, summary=summary, primary=pooled(list(summary.values())[:3]),
                extra=pooled(list(summary.values())[3:]))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
