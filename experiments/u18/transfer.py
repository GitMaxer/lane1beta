"""Role permutations, splitting and recombination under limited intervention budgets."""
import numpy as np
from hkb import TheoryHabitat
from hkb.witness import Unresolved
from .study import research, score, summarize, save, cost, interval
from .worlds import Circuit

CASES = ("copy", "recombine", "one_new", "two_new")
METHODS = ("scratch", "whole", "modules")


def donors(seed):
    book = TheoryHabitat()
    keys, logs = [], []
    for i, kind in enumerate(("donor_a", "donor_b")):
        lab = Circuit(seed, kind, i)
        log, version = research(lab, book=book)
        if version:
            keys.append(version.key)
        logs.append(log)
    return book, tuple(keys), logs


def run():
    rows, history = [], []
    for seed in range(18100, 18112):
        book, keys, logs = donors(seed)
        active = []
        for j, case in enumerate(CASES):
            lab = Circuit(seed, case, j+2)
            for budget in (18, 48):
                sessions = {}
                for method in METHODS:
                    parents = () if method == "scratch" else keys
                    session = research(lab, book=book, parents=parents, policy=method, budget=budget)
                    sessions[method] = session
                    if session[1] and parents:
                        active.append(session[1].key)
                rows.append(dict(seed=seed, case=case, truth=lab.edges, budget=budget,
                                 runs=score(lab, sessions)))
        blocked = 0
        if keys:
            book.withdraw(next(iter(sorted(book.active(keys[0]).origin.groups))))
            for key in set(active):
                try:
                    book.active(key)
                except Unresolved:
                    blocked += 1
                else:
                    raise ValueError("missed dependent version")
        history.append(dict(seed=seed, donors=logs, descendants=len(set(active)), blocked=blocked))
    summary = {}
    for budget in (18, 48):
        part = [r for r in rows if r["budget"] == budget]
        stats = {k: summarize([r["runs"][k] for r in part]) for k in METHODS}
        stats["delta"] = interval([np.mean([int(r["runs"]["modules"]["success"])
                    -int(r["runs"]["whole"]["success"]) for r in part if r["seed"] == seed])
                    for seed in range(18100, 18112)])
        stats["per_method"] = cost(48)*24+cost(budget)*len(part)
        summary[str(budget)] = stats
    return dict(paired=rows, summary=summary, history=history)


if __name__ == "__main__":
    save("transfer", run())
