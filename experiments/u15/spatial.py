"""One map, six disjoint sets of spatial tiles. No cross-lab claims or training."""
import argparse
import json
import numpy as np
from hkb.offspring import Archive, Evidence, score
from hkb.refutation import Formula, Region
from hkb.strategy import options, select_strategy
from hkb.validity import Sample, Chart
from hkb.witness import Source
from ..u13.spatial import HASH, table


def trial(seed, x, y, units, name, t):
    bins = np.minimum(15, np.floor(16*(x-x.min(0))/np.ptp(x, axis=0)).astype(int))
    split = np.random.default_rng(seed).permutation(256)[16*bins[:, 0]+bins[:, 1]] % 6

    def fold(i):
        return Sample.read(Source(name+".area."+str(i)), x[split == i], y[split == i], units, name)

    cal = fold(0)
    parent = Formula(("x",), float(np.median(cal.outputs)), 0.)
    chart = Chart.fit(parent.key, (cal,), parent.predict, t)
    archive = Archive(Region("reference", parent, chart, ()), Evidence(fold(1)))
    plan = options(archive, Evidence(fold(2)))
    methods = {k: select_strategy(plan, protect=False, fixed=(k, "sequential"))
               for k in ("simple", "ordinary", "compound")}
    methods["selection"] = select_strategy(plan, protect=False)
    methods["protected"] = select_strategy(plan, protect=True)
    a, b = Evidence(fold(3)), Evidence(fold(4))
    kept = {}
    for method, strategy in methods.items():
        f = strategy.family
        # These are tiles of one map. No Adjudication or Experience is issued.
        pairs = zip(f.evaluate(a), f.evaluate(b))
        kept[method] = [j for j, pair in enumerate(pairs) if all(s.state == "passed" for s in pair)]
    test = fold(5)
    before = test.outputs-parent.predict(test.inputs)
    outcomes, residuals = {}, {}
    for method, strategy in methods.items():
        owner, delta = strategy.family.route(test.inputs)
        mask = np.isin(owner, kept[method])
        after = before-delta*mask
        residuals[method] = after
        checks = [score(before[owner == j], after[owner == j], t) for j in kept[method]]
        total = score(before, after, t)
        outcomes[method] = dict(both=len(checks), repeated=sum(c.state == "passed" for c in checks),
                                short=sum(c.state == "insufficient" for c in checks),
                                chosen=strategy.action[0], repairs=len(strategy.family.repairs),
                                applied=int(sum(mask)), fixed=total.fixed, broken=total.broken,
                                rms=total.rms_after)
    reference = abs(residuals["ordinary"]) <= t
    for name, err in residuals.items():
        outcomes[name].update(lost=int(sum(reference & (abs(err) > t))),
                              gained=int(sum(~reference & (abs(err) <= t))))
    return dict(seed=seed, sizes=np.bincount(split).tolist(), before=total.rms_before, arms=outcomes)


def run(volcano, quakes):
    result = {}
    for name, path in (("volcano", volcano), ("quakes", quakes)):
        x, y, units, t = table(path, name)
        _, keep = np.unique(x, axis=0, return_index=True)
        rows = [trial(i, x[keep], y[keep], units, name, t) for i in range(15300, 15308)]
        summary = dict(parent_rms=float(np.mean([r["before"] for r in rows])))
        for method in rows[0]["arms"]:
            obs = [r["arms"][method] for r in rows]
            totals = {k: sum(q[k] for q in obs) for k in obs[0] if k not in ("rms", "chosen")}
            totals["mean_rms"] = float(np.mean([q["rms"] for q in obs]))
            summary[method] = totals
        result[name] = dict(sha256=HASH[name], cost_per_split=len(keep),
                            summary=summary, paired=rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("volcano")
    parser.add_argument("quakes")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, separators=(",", ":")))
