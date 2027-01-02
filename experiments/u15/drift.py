"""Frozen and monitored predictions on the same chronological windows."""
import json
import numpy as np
from hkb.evolution import evolve_family
from hkb.offspring import discover_children, Evidence
from hkb.sampling import Review
from hkb.validity import Sample
from hkb.watch import Sentinel
from hkb.witness import Source
from ..u14.paired import probe
from .worlds import Field

KINDS = ("stable", "permanent", "transient", "recovery", "after_last")
STEPS = 8


def start(seed):
    w = Field(seed, "smooth")
    f = evolve_family(discover_children(w.archive(), mode="flexible"))
    review = Review.audit(f, w.block(1), w.block(2))
    approved = probe(review, w.block(3).sample, "targeted", seed)
    return w, Sentinel(approved.decision)


def block(w, step, kind, test):
    rng = w.rng_for(15, step, int(test))
    x = rng.uniform(-2, 2, size=(256 if test else 1024, 2))
    flip = ((kind == "permanent" and step >= 2) or (kind == "recovery" and 2 <= step < 5)
            or (kind == "after_last" and test and step == STEPS-1)
            or (kind == "transient" and not test and step == 2)
            or (kind == "brief" and step == 2))
    y = w.law(x)+rng.normal(0., .0003, len(x))+(-1 if flip else 1)*w.signal(x, 0, rng)
    name = w.prefix+("test" if test else "monitor")+str(step)
    return Evidence(Sample.read(Source(name), x, y)), bool(flip)


def sequence(w, initial, kind):
    state = initial
    rows = []
    for step in range(STEPS):
        offer = block(w, step, kind, False)[0].sample
        seen = []

        def read(i):
            seen.append(i)
            return offer.outputs[i]

        state = state.observe(step, offer.inputs, offer.source, read)
        if len(set(seen)) != 4 or len(seen) != 4:
            raise ValueError("unbalanced monitoring")
        last = state.windows[-1]
        test, changed = block(w, step, kind, True)
        frozen, monitored = initial.evaluate(test), state.evaluate(test)
        y = np.asarray(test.sample.outputs)
        rows.append(dict(step=step, changed=changed, active=state.active, status=last.status,
                         matched=last.matches, reversed=last.reversed, indices=last.indices,
                         frozen=float(np.mean((frozen-y)**2)),
                         monitored=float(np.mean((monitored-y)**2))))
    return state, rows


def summary(rows):
    changed = [r for r in rows if r["changed"]]
    return dict(windows=len(rows), shifts=len(changed), missed=sum(r["active"] for r in changed),
                false_alerts=sum(not r["changed"] and r["status"] in ("suspect", "quarantined")
                                 for r in rows),
                withheld_stable=sum(not r["changed"] and not r["active"] for r in rows),
                frozen=float(np.sqrt(np.mean([r["frozen"] for r in rows]))),
                monitored=float(np.sqrt(np.mean([r["monitored"] for r in rows]))))


def run():
    paired = {k: [] for k in KINDS}
    for seed in range(15200, 15212):
        w, initial = start(seed)
        for k in KINDS:
            state, steps = sequence(w, initial, k)
            paired[k].append(dict(seed=seed, steps=steps))
            if k == "stable":
                stable = state.key
            if k == "after_last" and state.key != stable:
                raise ValueError("the final answer influenced the monitor")
    groups = {k: [r for row in v for r in row["steps"]] for k, v in paired.items()}
    return dict(by_case={k: summary(v) for k, v in groups.items()},
                summary=summary(sum(groups.values(), [])), paired=paired,
                cost_per_sequence=112+3*1024+4+STEPS*(4+256))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
