"""Prospective readings. Hidden physical truth stays on the scoring side."""
from collections import Counter
import json
import numpy as np
from hkb.witness import Source
from goa.discovery import investigate, _intervention
from goa.monitor import Reading, Watch
from .drum import topology, make, TOL


def run():
    totals = {}
    for seed in range(27000, 27016):
        p = float([240, 300, 360][seed % 3])
        blocks = [make(seed, p, "variable", i) for i in range(3)]
        law = investigate(topology(2*seed, (p,)), blocks[0], tolerance=TOL)
        law = law.verify(blocks[1]).verify(blocks[2])
        stable, shifted = [make(seed, p, kind, 6, 32) for kind in ("variable", "shift")]
        if any(_intervention(x) != _intervention(y) for x, y in zip(stable.cases, shifted.cases, strict=True)):
            raise ValueError("unpaired")
        rng = np.random.default_rng(seed)
        switch = int(rng.integers(1, 32))
        noise = rng.normal(0., .02, (2, 32))
        for kind in ("stable", "shift", "instrument"):
            reality = [shifted.outputs[i] if kind == "shift" and i >= switch
                       else stable.outputs[i] for i in range(32)]
            for interval in (0, 4, 8):
                log = totals.setdefault(f"{kind}/{interval}", Counter())
                watch = Watch(law, interval)
                log["possible"] += len(reality)
                predictions = []
                for i, case in enumerate(stable.cases):
                    value, watch = watch.step(case)
                    predictions.append(value)
                    if watch.pending is None:
                        continue
                    bias = 12. if kind == "instrument" and i >= switch else 0.
                    primary = Reading(Source("probe"), reality[i]+noise[0, i]+bias)
                    watch = watch.measure(primary)
                    log["measurements"] += 1
                    if watch.status == "awaiting_repeat":
                        watch = watch.repeat(Reading(Source("repeat"), reality[i]+noise[1, i]))
                        log["measurements"] += 1
                        break
                log[watch.status] += 1
                log["issued"] += len(predictions)
                log["wrong"] += sum(int(abs(y-reality[i]) > TOL) for i, y in enumerate(predictions))
    return {k: dict(v) for k, v in totals.items()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
