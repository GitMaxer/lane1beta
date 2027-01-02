"""Same perturbations at three amplitudes, with and without continued inquiry."""
import numpy as np
from .study import research, score, summarize, save, interval, cost
from .worlds import Circuit

LEVELS = (.000003, .00008, .0003)
SEEDS = range(18500, 18512)
METHODS = ("random", "active", "random_repair", "active_repair")


def run():
    paired, summary = [], {}
    for noise in LEVELS:
        rows = []
        for seed in SEEDS:
            for case in ("cascade", "ring", "coupled"):
                lab = Circuit(seed, case, noise=noise)
                menu = np.random.default_rng([seed, 87]).uniform(-1., 1., (96, 2))
                lab.menu = tuple(map(tuple, menu.tolist()))
                sessions = {}
                for method in METHODS:
                    rng = np.random.default_rng(seed) if method.startswith("random") else None
                    sessions[method] = research(lab, rng=rng, repair=method.endswith("repair"))
                rows.append(dict(seed=seed, case=case, noise=noise, truth=lab.edges,
                                 runs=score(lab, sessions)))
        paired.extend(rows)
        stats = {k: summarize([r["runs"][k] for r in rows]) for k in METHODS}
        for name, a, b in (("choice", "active", "random"),
                           ("retry", "active_repair", "active"),
                           ("combined", "active_repair", "random_repair")):
            stats[name] = interval([np.mean([int(r["runs"][a]["success"])
                                -int(r["runs"][b]["success"]) for r in rows if r["seed"] == seed])
                                for seed in SEEDS])
        summary[str(noise)] = stats
    return dict(paired=paired, summary=summary, per_method=cost(48)*len(paired))


if __name__ == "__main__":
    save("robustness", run())
