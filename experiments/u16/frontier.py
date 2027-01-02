"""Generate interventions and test the structural lower bound on new blocks."""
from dataclasses import replace
from itertools import product
from hkb import TheoryBook, form_theories
from hkb.composition import disjoint_witnesses, label
from hkb.witness import Unresolved
from .session import Session, replicate
from .study import summarize, paired_interval, save, NOISE
from .worlds import MECHANISMS, World

STRATEGIES = ("two", "plan", "third", "generate")


class Extended(World):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        reserved = set(self.plan.first+self.plan.second)
        self.grid = tuple(p for p in product(range(1, 32), repeat=2) if p not in reserved)

    def intervene(self, point, number):
        if point not in self.grid and point not in self.plan.menu:
            raise ValueError("unavailable intervention")
        return self._batch([point], "probe"+str(number))


def search(world, strategy, *, expansion=False):
    current = form_theories(*world.opening())
    log = dict(state="pending", order=len(current.symbol.step), probes=[],
               survivors=[], errors=[], revisions=[])
    job = Session(TheoryBook(), log, current)
    budget = 4 if expansion else (2 if strategy in ("two", "plan") else 3)
    try:
        for i in range(budget):
            if not expansion and i >= 2 and len(current.candidates) == 1:
                break
            menu = world.plan.menu
            if expansion:
                if i < 2:
                    menu = tuple(p for p in world.grid if max(p) <= 20)
                elif strategy == "generate":
                    menu = world.grid
            elif strategy == "generate" and i == 2:
                menu = world.grid
            q = current.ask(menu, plan=(strategy == "plan" and i == 0))
            current = current.answer(q, world.intervene(q.point, i))
            log["probes"].append([*q.point, len(current.candidates)])
            if not current.candidates:
                if not expansion or strategy == "closed" or i >= 2 or current.revised_at:
                    raise Unresolved("all_refuted")
                current = current.revise()
                log["revisions"].append([i+1, len(current.candidates)])
        if len(current.candidates) != 1:
            raise Unresolved("ambiguous")
    except Unresolved as exc:
        log["state"] = str(exc)
    job.contest = current
    log["survivors"] = list(map(label, current.candidates))
    return job


def evaluate(world, strategies, *, expansion=False):
    jobs = {k: search(world, k, expansion=expansion) for k in strategies}
    audits = world.audits()
    for session in jobs.values():
        replicate(session, audits, world.plan.future)
    test = world.reveal()
    return {k: j.score(test) for k, j in jobs.items()}


def report(rows, strategies, cases):
    def aggregate(group):
        return {k: summarize([r["runs"][k] for r in group]) for k in strategies}
    return dict(summary=aggregate(rows),
                by_mechanism={m: aggregate([r for r in rows if r["case"] == m]) for m in cases},
                probes={k: sum(len(r["runs"][k]["probes"]) for r in rows) for k in strategies},
                delta=paired_interval(rows, strategies[-1], strategies[0]), paired=rows)


def run():
    result = {label(k): list(map(label, v)) for k, v in disjoint_witnesses().items()}
    cases = MECHANISMS+("constant_gap",)
    rows = []
    for seed in range(16300, 16312):
        for case in cases:
            fixed = case == "constant_gap"
            world = Extended(seed, "difference" if fixed else case, NOISE)
            if fixed:
                world.plan = replace(world.plan, future=tuple((x, x+1) for x in range(64, 96)))
            rows.append(dict(seed=seed, case=case, runs=evaluate(world, STRATEGIES)))
    return dict(report(rows, STRATEGIES, cases), certificate=result)


if __name__ == "__main__":
    save("frontier", run())
