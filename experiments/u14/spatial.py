"""Exploratory blocked validation on two maps, never independent instruments."""
import argparse
import json
import numpy as np
from hkb.evolution import evolve_family
from hkb.offspring import Archive, Evidence, discover_children, score
from hkb.refutation import Formula, Region
from hkb.validity import Sample, Chart
from hkb.witness import Source
from ..u13.spatial import HASH, table

METHODS = ("signed", "flexible", "free")


def trial(seed, x, y, units, name, tolerance):
    bins = np.minimum(15, np.floor(16*(x-x.min(0))/np.ptp(x, axis=0)).astype(int))
    split = np.random.default_rng(seed).permutation(256)[16*bins[:, 0]+bins[:, 1]] % 5

    def fold(i):
        # Distinct geometric partitions of one source. Evaluated with Family.evaluate
        # only. Do not construct an Adjudication or train a Vocabulary from these.
        return Sample.read(Source(name+".area."+str(i)), x[split == i], y[split == i], units, name)

    cal = fold(0)
    parent = Formula(("x",), float(np.median(cal.outputs)), 0.)
    chart = Chart.fit(parent.key, (cal,), parent.predict, tolerance)
    archive = Archive(Region("reference", parent, chart, ()), Evidence(fold(1)))
    legacy = discover_children(archive, mode="flexible")
    families = dict(signed=discover_children(archive), flexible=legacy, free=evolve_family(legacy))
    a, b = Evidence(fold(2)), Evidence(fold(3))
    kept = {}
    for method, family in families.items():
        pairs = zip(family.evaluate(a), family.evaluate(b))
        kept[method] = [j for j, pair in enumerate(pairs) if all(s.state == "passed" for s in pair)]
    test = fold(4)
    before = test.outputs-parent.predict(test.inputs)
    outcomes = {}
    for method, family in families.items():
        owner, delta = family.route(test.inputs)
        mask = np.isin(owner, kept[method])
        after = before-delta*mask
        checks = [score(before[owner == j], after[owner == j], tolerance) for j in kept[method]]
        total = score(before, after, tolerance)
        outcomes[method] = dict(both=len(checks), repeated=sum(c.state == "passed" for c in checks),
                                short=sum(c.state == "insufficient" for c in checks),
                                applied=int(sum(mask)), fixed=total.fixed, broken=total.broken,
                                rms=total.rms_after)
    return dict(seed=seed, sizes=np.bincount(split).tolist(), before=total.rms_before, arms=outcomes)


def run(volcano, quakes):
    result = {}
    for name, path in (("volcano", volcano), ("quakes", quakes)):
        x, y, units, t = table(path, name)
        _, keep = np.unique(x, axis=0, return_index=True)
        rows = [trial(i, x[keep], y[keep], units, name, t) for i in [13992, *range(14600, 14608)]]
        new = rows[1:]
        summary = dict(parent_rms=float(np.mean([r["before"] for r in new])))
        for method in METHODS:
            obs = [r["arms"][method] for r in new]
            totals = {k: sum(q[k] for q in obs) for k in obs[0] if k != "rms"}
            totals.update(mean_rms=float(np.mean([q["rms"] for q in obs])),
                          better_than_parent=sum(q["rms"] < r["before"] for q, r in zip(obs, new)),
                          better_than_flexible=sum(q["rms"] < r["arms"]["flexible"]["rms"]
                                                   for q, r in zip(obs, new)))
            summary[method] = totals
        result[name] = dict(sha256=HASH[name], cost_per_split=len(keep),
                            prior=rows[0], summary=summary, paired=new)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("volcano")
    parser.add_argument("quakes")
    print(json.dumps(run(**vars(parser.parse_args())), allow_nan=False, separators=(",", ":")))
