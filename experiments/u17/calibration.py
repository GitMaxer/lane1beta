"""Pay the same price for the target, but choose the states on which to read it."""
from hkb import LivingBook
from .study import research, score, summarize, save, interval
from .worlds import Lab
from .transfer import DOMAINS
import numpy as np

METHODS = ("axis", "selected", "axis_more", "selected_more")


def run():
    rows = []
    for seed in range(17400, 17416):
        _, donor = research(Lab(seed))
        for domain in DOMAINS:
            lab = Lab(seed, kind="fork", domain=domain, short=True)
            jobs = {}
            for method in METHODS:
                book = LivingBook()
                parents = () if donor is None else (book.register(donor),)
                jobs[method] = research(lab, book=book, parents=parents, policy="evolve",
                                        extend=method.endswith("more"),
                                        select_targets=method.startswith("selected"))
            for left, right in ((0, 1), (2, 3)):
                a, b = [jobs[METHODS[k]][0] for k in (left, right)]
                if a["probes"] != b["probes"] or a["extensions"] != b["extensions"]:
                    raise ValueError("target influenced upstream experiment")
            rows.append(dict(seed=seed, domain=domain, runs=score(lab, jobs)))
    summary = {k: summarize([r["runs"][k] for r in rows]) for k in METHODS}
    delta = interval([np.mean([int(t["runs"]["selected_more"]["success"])
                               -int(t["runs"]["axis_more"]["success"])
                               for t in rows if t["seed"] == seed]) for seed in range(17400, 17416)])
    costs = {k: 2488*len(rows)+576*summary[k]["extensions"] for k in METHODS}
    return dict(paired=rows, summary=summary, delta=delta, costs=costs)


if __name__ == "__main__":
    save("calibration", run())
