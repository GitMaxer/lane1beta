"""Fresh worlds after the first transfer failure. Fit never sees the probe or test target."""
import json
import numpy as np
from hkb.offspring import discover_children, screen_transfer
from .study import metrics, METRICS
from .worlds import World, CASES

METHODS = ("signed", "flexible", "random", "targeted")
COLUMNS = METRICS+("queries", "lost")


def trial(seed, kind):
    w = World(seed, kind)
    archive = w.archive()
    families = {k: discover_children(archive, mode=k) for k in METHODS[:2]}
    a, b = w.block(1), w.block(2)
    decisions = {k: f.audit(a, b) for k, f in families.items()}
    offer = w.block(3).sample
    for method in METHODS[2:]:
        seen = []

        def read(i):
            assert i not in seen
            seen.append(i)
            return offer.outputs[i]

        d = screen_transfer(decisions["flexible"], offer.inputs, offer.source, read,
                            policy=method, seed=seed+3)
        decisions[method] = d
        assert seen == [i for g in d.probes for i in g.indices]
        assert len(seen) <= 4*len(decisions["flexible"].children)
    final = w.block(4)
    results = {m: d.transfer(final) for m, d in decisions.items()}
    reference = results["flexible"]
    good = {c.group for c, (_, s) in zip(decisions["flexible"].children, reference.checks)
            if s.state == "passed"}
    rows = []
    for m in METHODS:
        d = decisions[m]
        lost = len(good-{c.group for c in d.children}) if m in METHODS[2:] else 0
        rows.append((*metrics(d, results[m]), sum(len(q.indices) for q in d.probes), lost))
    return ((seed, len(archive.events), reference.test_collisions,
             round(reference.performance.rms_before**2, 15)), *rows)


def aggregate(rows):
    n = sum(r[0][1] for r in rows)
    out = dict(collisions=n, test_collisions=sum(r[0][2] for r in rows),
               parent_rms=float(np.sqrt(np.mean([r[0][3] for r in rows]))))
    for j, k in enumerate(METHODS, 1):
        m = dict(zip(COLUMNS, map(sum, zip(*(r[j] for r in rows)))))
        m["rms"] = float(np.sqrt(m.pop("mse")/len(rows)))
        m["rate"] = m["credited"]/n if n else None
        out[k] = m
    return out


def run():
    paired = {k: [trial(seed, k) for seed in range(13100, 13124)] for k in CASES}
    summary = aggregate(sum(paired.values(), []))
    per_case = {k: aggregate(v) for k, v in paired.items()}
    return dict(columns=(("seed", "collisions", "test_collisions", "base_mse"), *METHODS),
                metrics=COLUMNS, summary=summary, by_case=per_case, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
