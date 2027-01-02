"""Repeat the U11 observational twins before and after a new sensor."""
import json
from dataclasses import replace
import numpy as np
from hkb.observer import Path, from_stream
from hkb.stream import interrogate
from hkb.witness import Source
from ..u11.paths import Continuous, PATHS

CAUSES = ("object", "pickup", "shared_fault")
SIGNATURES = ((1., 1., 1.), (1., 0., 1.), (0., 1., 0.))


def trial(seed, case):
    plant = Continuous(seed, case)
    result = interrogate(PATHS, plant.read, seed=seed)
    view = from_stream(result, CAUSES, SIGNATURES, PATHS)
    repeat = Path(Source("copy"), SIGNATURES[1], .1)
    path = Path(Source("isolated"), (1., 0., 0.), 4.)
    duplicate = Path(Source("linked", ("main",)), path.response, .1)
    premium = Path(Source("second"), path.response, 7.)
    options = (duplicate, repeat, premium, path)
    assert view.choose(options, 3.) is None
    assert view.choose([repeat, replace(path, available=False)], 10.) is None
    selected = view.choose(options, 8.)
    assert selected == path
    assert view.choose([premium, replace(path, price=8.)], 8.) == premium
    # Extra sensor sees the physical pulse plus its own noise. The cause label
    # never crosses the observer boundary. Its isolation is a simulator assumption.
    rng = np.random.default_rng(seed+81)
    signs = rng.choice([-1., 1.], 32)
    force = plant.kick if case == "object" else 0.
    extra = force*signs+rng.normal(0., .004, len(signs))
    baseline = np.mean([w.effect[0] for w in result.windows])
    observed = float(np.mean(signs*extra)/baseline)
    revised = view.record(selected, observed)
    assert revised.choose(options, 8.) is None
    restored = revised.without("isolated")
    return result.trace, dict(old=result.status, before=view.alternatives,
                              after=revised.alternatives, withdrew=restored.alternatives,
                              measurement=observed)


def run():
    paired = []
    for seed in range(12300, 12324):
        trace, a = trial(seed, "object")
        same, b = trial(seed, "shared_fault")
        assert trace == same
        paired.append(dict(object=a, shared_fault=b))
    rows = [(k, r) for pair in paired for k, r in pair.items()]
    return dict(paired=paired, summary=dict(
        wrong_before=sum(r["old"] != k for k, r in rows),
        uncertain=sum(len(r["before"]) > 1 for k, r in rows),
        correct_after=sum(r["after"] == (k,) for k, r in rows),
        restored=sum(r["before"] == r["withdrew"] for k, r in rows)))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
