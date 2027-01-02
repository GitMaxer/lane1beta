"""Fixed baselines, learned responses, and preservation at equal total budget."""
from collections import Counter
import json
import numpy as np
from hkb.strategy import ACTIONS, options, select_strategy
from hkb.compound import Program
from .worlds import Field, CASES, train

TRAIN_COST = 112+6*1024
TEST_COST = 112+5*1024+4


def prepare(w, book):
    archive, s = w.archive(), w.selection()
    all_forms = options(archive, s)
    recalled = book.plan(archive, s)
    strategies = {k: select_strategy(all_forms, fixed=(k, "sequential"), protect=False)
                  for k in ("simple", "ordinary", "compound")}
    strategies["selection"] = select_strategy(all_forms, protect=False)
    strategies["recalled"] = select_strategy(recalled, protect=False)
    strategies["learned"] = select_strategy(recalled, history=book, protect=False)
    strategies["protected"] = select_strategy(recalled, history=book, protect=True)
    audits = w.block(1), w.block(2)
    offer = w.block(3).sample
    locked = {}
    for name, strategy in strategies.items():
        seen = []

        def read(i):
            if i in seen or len(seen) == 4:
                raise ValueError("excess acquisitions")
            seen.append(i)
            return offer.outputs[i]

        d = strategy.run(audits, offer.inputs, offer.source, read, seed=w.seed+9)
        if tuple(seen) != d.index or len(seen) != 4:
            raise ValueError("unbalanced acquisition")
        locked[name] = d
    return strategies, locked


def trial(seed, kind, book):
    w = Field(seed, kind)
    strategies, locked = prepare(w, book)
    test = w.block(4)
    s = test.sample

    def predict(d):
        return d.decision.predict(s.inputs, units=s.units, mode=s.mode, probe=True)[0]

    previous = predict(locked["ordinary"])
    t = w.parent.chart.tolerance
    old = abs(s.outputs-previous) <= t
    row = {}
    for name, result in locked.items():
        plan = strategies[name]
        report = result.decision.transfer(test)
        checks = [check.state for _, check in report.checks]
        good = abs(s.outputs-predict(result)) <= t
        f = plan.family
        recipe = [m.recipe for m in f.models if isinstance(m, Program)]
        row[name] = dict(action=plan.action, status=result.status, probes=result.index,
                         repairs=len(f.repairs), recipes=recipe,
                         attempts=plan.attempts, k=len(report.credited),
                         confirmed=checks.count("passed"), false=checks.count("failed"),
                         short=checks.count("insufficient"), applied=report.applied,
                         fixes=report.performance.fixed, broken=report.performance.broken,
                         lost=int(sum(old & ~good)), gained=int(sum(~old & good)),
                         mse=report.performance.rms_after**2)
    return dict(seed=seed, n=len(f.archive.events), groups=len(f.groups),
                parent=report.performance.rms_before**2, old_good=int(sum(old)), arms=row)


def summary(rows):
    n = sum(r["n"] for r in rows)
    d = dict(n=n, worlds=len(rows), groups=sum(r["groups"] for r in rows),
             old_good=sum(r["old_good"] for r in rows),
             parent_rms=float(np.sqrt(np.mean([r["parent"] for r in rows]))))
    for k in rows[0]["arms"]:
        obs = [r["arms"][k] for r in rows]
        m = {key: sum(q[key] for q in obs) for key in
             ("attempts", "k", "confirmed", "false", "short", "applied", "fixes",
              "broken", "lost", "gained", "repairs")}
        m.update(rate=m["k"]/n if n else None, coverage=m["applied"]/(1024*len(rows)),
                 refused=len(rows)-m["confirmed"]-m["false"]-m["short"],
                 rms=float(np.sqrt(np.mean([q["mse"] for q in obs]))),
                 actions=dict(Counter("/".join(q["action"]) for q in obs)))
        d[k] = m
    return d


def intervals(paired):
    blocks = list(zip(*paired.values()))
    rng = np.random.default_rng(151)
    draw = rng.integers(len(blocks), size=(4000, len(blocks)))
    n = np.asarray([sum(r["n"] for r in b) for b in blocks])[draw].sum(axis=1)
    rates = {}
    for name in blocks[0][0]["arms"]:
        k = np.asarray([sum(r["arms"][name]["k"] for r in b) for b in blocks])
        rates[name] = k[draw].sum(axis=1)/n
    return {k: np.quantile(v-rates["ordinary"], [.025, .975]).tolist()
            for k, v in rates.items() if k != "ordinary"}


def run(book=None):
    if book is None:
        book = train()
    paired = {kind: [trial(seed, kind, book) for seed in range(15100, 15112)] for kind in CASES}
    log = [dict(seed=15000+i, features=e.features, losses=e.losses, supported=e.supported)
           for i, e in enumerate(book.episodes)]
    return dict(actions=ACTIONS, history=log, recipes=book.recipes,
                total_cost=TRAIN_COST*len(log)+TEST_COST*sum(map(len, paired.values())),
                summary=summary(sum(paired.values(), [])), gains_vs_14=intervals(paired),
                by_case={k: summary(v) for k, v in paired.items()}, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
