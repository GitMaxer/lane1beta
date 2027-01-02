"""Short-axis identification against long-axis, target-free counterexamples."""
import numpy as np
from hkb import LivingBook
from .study import research, score, summarize, save, interval
from .worlds import Lab
from .transfer import DOMAINS

METHODS = ("previous", "random", "active")


def run():
    rows = []
    for seed in range(17600, 17616):
        _, donor = research(Lab(seed))
        for domain in DOMAINS+("near",):
            lab = Lab(seed, kind="fork", domain=domain, short=True)
            jobs = {}
            for method in METHODS:
                book = LivingBook()
                parents = () if donor is None else (book.register(donor),)
                jobs[method] = research(lab, book=book, parents=parents, policy="evolve",
                                        extend=True, select_targets=True,
                                        horizon=None if method=="previous" else method,
                                        challenge_rng=np.random.default_rng(seed))
            rows.append(dict(seed=seed, domain=domain, runs=score(lab, jobs)))
    summary = {k: summarize([r["runs"][k] for r in rows]) for k in METHODS}
    costs = {k: 2488*len(rows)+576*summary[k]["extensions"]
             +36*sum("horizon" in r["runs"][k] for r in rows) for k in METHODS}
    delta = interval([np.mean([int(t["runs"]["active"]["success"])
                               -int(t["runs"]["previous"]["success"])
                               for t in rows if t["seed"] == seed]) for seed in range(17600, 17616)])
    return dict(paired=rows, summary=summary, delta=delta, costs=costs)


if __name__ == "__main__":
    save("horizon", run())
