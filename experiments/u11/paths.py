"""Observational twins and controls. A different state at every single tick."""
from collections import Counter
import json
import numpy as np
from hkb.core import digest
from hkb.stream import Reading, interrogate
from hkb.witness import Source

CASES = ("object", "pickup", "both", "cancel", "drift", "broken", "tail", "lead",
         "change", "small", "shared_fault")
PATHS = (Source("main"), Source("independent"), Source("dummy"))


class Continuous:
    def __init__(self, seed, case):
        self.case = case
        self.rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(71,)))
        self.tick = 0
        self.level = self.rng.normal()
        self.kick = self.rng.choice([-1., 1.])*self.rng.uniform(.16, .22)
        self.records = []

    def read(self, q):
        if q.ticks[0] != self.tick:
            raise ValueError("the plant cannot reset")
        k, case = self.kick, self.case
        physical, pickup = {
            "object": (k, 0), "pickup": (0, k), "both": (k, .13),
            "cancel": (k, -k), "drift": (0, 0), "broken": (0, k),
            "tail": (k, 0), "lead": (k, 0), "small": (.044, 0),
            "change": (k if q.index < 24 else -k, 0), "shared_fault": (0, k)
        }[case]
        out = []
        for j in range(8):
            self.level += .0013+self.rng.normal(0, .0008)
            state = self.level+.018*np.sin(self.tick/31)
            active = (4 <= j < 6 or case == "tail" and j >= 6 or case == "lead" and j in (2, 3))
            impulse = q.sign*float(active)
            main = state+(physical+pickup)*impulse
            # Deliberately violate the two exclusion assumptions together.
            ref = state+(pickup if case == "shared_fault" else physical)*impulse
            dummy = 0 if case in ("broken", "shared_fault") else pickup*impulse
            out.append(np.asarray([main, ref, dummy])+self.rng.normal(0, .002, 3))
            self.tick += 1
        self.records.append(np.array(out))
        return Reading(q, q.ticks, np.array(out))


def trial(seed, case):
    plant = Continuous(seed, case)
    result = interrogate(PATHS, plant.read, seed=seed)
    x = np.asarray(plant.records)[:, :, 0]
    # The single-path comparator sees the very same measurements.
    def replay(q):
        return Reading(q, q.ticks, x[q.index, :, None])

    one = interrogate(PATHS[:1], replay, seed=seed)
    before_after = float(x[24:].mean()-x[:24].mean())
    detected = all(w.p[0] <= .01 and abs(w.effect[0]) >= .08 for w in one.windows)
    expected = {"object": "object", "pickup": "pickup", "both": "both",
                "cancel": "both", "drift": "below_margin", "shared_fault": "pickup"}
    err = None
    if result.estimate and case in expected:
        p = plant.kick if case in ("object", "both", "cancel") else 0
        err = abs(result.estimate[0]-p)
    return dict(status=result.status, detected=detected, naive=before_after,
                wrong=result.estimate is not None and result.status != expected.get(case),
                error=err, primary=digest(x.tolist()), record=digest(result.trace),
                estimate=result.estimate, p=[w.p for w in result.windows], single=one.status)


def run():
    paired, summary = [], {}
    for seed in range(11300, 11324):
        row = {case: trial(seed, case) for case in CASES}
        for a, b in (("object", "pickup"), ("cancel", "drift")):
            if row[a]["primary"] != row[b]["primary"]:
                raise ValueError("primary records are distinguishable")
        paired.append(dict(seed=seed, results=row))
    for case in CASES:
        items = [r["results"][case] for r in paired]
        err = [r["error"] for r in items if r["error"] is not None]
        summary[case] = dict(status=dict(Counter(r["status"] for r in items)),
                             detected=sum(r["detected"] for r in items),
                             naive=sum(abs(r["naive"]) >= .08 for r in items),
                             wrong=sum(r["wrong"] for r in items),
                             mae=float(np.mean(err)) if err else None)
    return dict(summary=summary, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
