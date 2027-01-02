"""Blind, paired comparison. All policies freeze before witnesses are sampled."""
import json
import numpy as np
from hkb.offspring import discover_children
from .worlds import CASES, SEEDS, World

METHODS = ("single", "unsigned", "constant", "signed")
COMMON = ("seed", "collisions", "outside", "test_collisions", "base_mse")
METRICS = ("groups", "isolated", "fitted", "admitted", "confirmed", "failed", "short",
           "credited", "applied", "fixed", "broken", "mse")


def metrics(verdict, result):
    f = verdict.family
    s = result.performance
    states = [c.state for key, c in result.checks]
    n = len(result.credited)
    assert len(set(result.credited)) == n <= len(f.archive.events)
    return (len(f.groups), len(f.unassigned), sum(c is not None for c in f.models),
            len(verdict.children), states.count("passed"), states.count("failed"),
            states.count("insufficient"), n, result.applied, s.fixed, s.broken,
            round(s.rms_after**2, 15))


def compare(archive, acquire, methods=METHODS):
    families = {m: discover_children(archive, mode=m) for m in methods}
    a, b = acquire(1), acquire(2)
    decisions = {m: f.audit(a, b) for m, f in families.items()}
    final = acquire(3)
    transfers = {m: d.transfer(final) for m, d in decisions.items()}
    return decisions, transfers


def trial(seed, kind):
    w = World(seed, kind)
    archive = w.archive()
    approved, transfers = compare(archive, w.block)
    first = transfers[METHODS[0]]
    common = (seed, len(archive.events), sum(not e.supported for e in archive.events),
              first.test_collisions, round(first.performance.rms_before**2, 15))
    return (common, *(metrics(approved[m], transfers[m]) for m in METHODS))


def ratio(a, b):
    return float(a/b) if b else None


def summary(rows):
    base = dict(zip(COMMON, map(sum, zip(*(r[0] for r in rows)))))
    del base["seed"]
    base["parent_rms"] = float(np.sqrt(base.pop("base_mse")/len(rows)))
    results = {"base": base}
    for i, method in enumerate(METHODS, 1):
        m = dict(zip(METRICS, map(sum, zip(*(r[i] for r in rows)))))
        m.update(yield_events=ratio(m["credited"], base["collisions"]),
                 yield_groups=ratio(m["confirmed"], m["groups"]),
                 test_recovery=ratio(m["fixed"], base["test_collisions"]),
                 rms=float(np.sqrt(m.pop("mse")/len(rows))))
        results[method] = m
    return results


def bootstrap(paired):
    # Reuse the same resampled seed blocks for all methods and all worlds.
    rows = list(paired.values())
    n = len(rows[0])
    draws = np.random.default_rng(13991).integers(n, size=(4000, n))

    def totals(i, j):
        sums = np.sum([[r[i][j] for r in group] for group in rows], axis=0)
        return sums[draws].sum(axis=1)

    def interval(x):
        return np.quantile(x, [.025, .975]).tolist()

    count = totals(0, COMMON.index("collisions"))
    rates = {m: totals(i, METRICS.index("credited"))/count for i, m in enumerate(METHODS, 1)}
    group_rate = totals(4, METRICS.index("confirmed"))/totals(4, METRICS.index("groups"))
    return dict(events=interval(rates["signed"]), groups=interval(group_rate),
                paired_gains={m: interval(rates["signed"]-rates[m]) for m in METHODS[:-1]})


def run():
    paired = {k: [trial(seed, k) for seed in SEEDS] for k in CASES}
    summary_all = summary(sum(paired.values(), []))
    per_case = {k: summary(v) for k, v in paired.items()}
    sensitivity = {}
    for kind in CASES:
        sensitivity[kind] = summary([r for k in paired if k != kind for r in paired[k]])["signed"]["yield_events"]
    return dict(summary=summary_all, intervals=bootstrap(paired), omitting=sensitivity,
                by_case=per_case, columns=(COMMON, *METHODS), metrics=METRICS, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
