"""Exploratory challenges, outside the registered nine runs."""
from collections import Counter
from dataclasses import asdict, replace
import json
import numpy as np
from hkb import Map, Chart, Law, Role, Fact, alternatives, inspect, diagnose
from .worlds import generate
from .benchmark import learn


def supplier(seed):
    split = generate(5000, seed)
    world = split.visible
    law = learn(split, seed)[0].law
    def swap(f):
        mid = world.lookup(f.scope, f.subject, "b")[0].obj
        return world.lookup(f.scope, mid, "a")[0].obj
    targets = [f for f in split.hidden if world.lookup(f.scope, f.subject, "mode")[0].obj == "day"]
    damaged = world.revise(add=[replace(f, obj=swap(f), source="vendor") for f in targets])
    rows = [inspect(damaged, law, f.scope, f.subject)[0] for f in targets]
    bad = [row for row in rows if row.status == "collision"]
    a = diagnose(bad, include_sources=False)
    b = diagnose(bad, include_sources=True)
    # Independent reading of the same question. Keep the original contradictory
    # observation in the old snapshot, and compare the two in their union.
    case = next(f for f in targets if swap(f) != f.obj)
    retest = replace(case, key="retest", source="other")
    independent = damaged.revise(retract=[case.key], add=[retest])
    combined = damaged.revise(add=[retest])
    verify = inspect(independent, law, case.scope, case.subject)[0]
    union = inspect(combined, law, case.scope, case.subject)[0]
    assert a.alternatives == (("law:" + law.key,),)
    assert b.alternatives == (("law:" + law.key,), ("source:vendor",))
    assert verify.status == "supported" and union.status == "map_conflict"
    return dict(seed=seed, total=len(targets), conflicts=len(bad), records_only=asdict(a),
                with_sources=asdict(b), retest_only=verify.status, both_observed=union.status)


def uncertain(seed):
    rng = np.random.default_rng(seed)
    roles = tuple(Role(k, "node", "node") for k in ("a", "b", "h")) + (
        Role("mode", "node", "flag"),)
    laws = (Law("one", ("a", "b"), "h", ("mode", "one")),
            Law("two", ("b", "a"), "h", ("mode", "two")))
    counts = Counter()
    worst = 0.
    for block in range(12):
        names = [f"{seed}.{block}.{i}" for i in range(40)]
        a, b = rng.integers(0, 40, (2, 40))
        truth = np.where(np.arange(40) % 2 == 0, b[a], a[b])
        rows = []
        for j, k in enumerate(names):
            for r, obj in (("a", names[a[j]]), ("b", names[b[j]]),
                           ("mode", ("one", "two")[j % 2])):
                rows.append(Fact(k+r, "s", k, r, obj, r))
        world = Map(dict.fromkeys(names, "node") | {"one":"flag", "two":"flag"},
                    roles, tuple(rows))
        chart = Chart(world, "s", names, ("a", "b"), width=128, seed=seed)
        narrow = Chart(world, "s", names, ("a", "b"), width=24, seed=seed)
        pairs = [(i,j) for i in range(0,40,2) for j in range(1,40,2)]
        for agree in (True, False):
            candidates = [(i,j) for i,j in pairs if bool(truth[i] == truth[j]) == agree]
            # Report the number available and cap each stratum separately.
            counts["available_same" if agree else "available_different"] += len(candidates)
            rng.shuffle(candidates)
            for i,j in candidates[:10]:
                options = ((names[i], 0.5), (names[j], 0.5))
                out = alternatives(world, chart, laws, options)
                low = alternatives(world, narrow, laws, options)
                counts["low_" + low.status] += 1
                counts["same" if agree else "different"] += 1
                counts["common_order_wrong_distribution"] += int(a[b[j]] != b[a[j]])
                counts["first_only_wrong_distribution"] += int(not agree)
                assert out.status == ("consensus" if agree else "ambiguous")
                assert out.value == (names[truth[i]] if agree else None)
                assert {k for k, _ in out.distribution} == {names[truth[i]], names[truth[j]]}
                assert low.value is None
                counts[out.status] += 1
                worst = max(worst, out.error)
    return dict(seed=seed, metrics=dict(counts), worst_l1=worst)


def run():
    seeds = (1913, 1931, 1973)
    return {"supplier": [supplier(s) for s in seeds],
            "alternatives": [uncertain(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
