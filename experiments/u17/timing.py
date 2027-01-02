"""A second preregistered schedule. This module does not evaluate test points."""
import json
import numpy as np
from hkb import LivingBook, LiveMonitor, Sample, Source, setting
from hkb.experimental import locations
from .prospective import CASES
from .chronology import menus
from .study import research, ROOT
from .worlds import Lab

SCENARIOS = CASES+("negative", "between", "last")
POLICIES = ("before", "live", "adaptive")


def changes(lab, case, time):
    if time < 0:
        return {}, 0.
    start = {"startup": 0, "midway": 16, "after": 28, "between": 19, "last": 30}
    if time >= start.get(case, 33) or (case == "return" and 8 <= time < 24):
        return {"reverse": lab.seed % 3}, 0.
    if case == "edge" and time >= 8:
        return {"cut": tuple(np.argwhere(lab.edges != 0)[lab.seed % 2])}, 0.
    if case == "outside" and time >= 16:
        return {}, 1.7
    if case == "negative" and time >= 8:
        return {}, -.55-(lab.seed % 5)*.11
    return {}, 0.


def execute(lab, case, book, key, policy):
    path = locations(lab.future)
    stream = LiveMonitor(book, key, path)
    panels = menus(lab.seed)
    if policy == "before":
        panels = (sum(panels, ()),)
    if policy == "adaptive":
        panels = tuple(p[i:i+32] for p in panels for i in (0, 32))
    size = 32//len(panels)

    def observe(block, meter, point):
        time = -1 if policy == "before" else block*size
        action, delta = changes(lab, case, time)
        if case == "meter" and time == 16 and meter == 0:
            delta += 4.
        if point in path:
            raise ValueError("test leakage")
        value = lab.goal((setting(*point),), **action)[0]+delta
        return Sample.read(Source(f"probe.{time}.{meter}"), [point], [value], mode=lab.setup.mode)

    for i, menu in enumerate(panels):
        stream.advance(i, size, menu, observe, count=12 if policy == "before" else 3,
                       adaptive=policy == "adaptive")
    count = sum(len(d.readings) for d in stream.history)
    if count > 12:
        raise ValueError("budget exceeded")
    return dict(count=count, prediction=[v for d in stream.history for v in d.prediction],
                checks=[dict(step=i*size, points=d.controls, values=d.readings,
                             decision=d.selected, offset=d.offset) for i, d in enumerate(stream.history)])


def run():
    blocks = []
    for seed in range(17500, 17516):
        lab = Lab(seed)
        book = LivingBook()
        log, ruling = research(lab, book=book)
        cases = {}
        for case in SCENARIOS:
            cases[case] = {p: (execute(lab, case, book, ruling.key, p) if ruling else
                                dict(count=0, prediction=[0.]*32, checks=[])) for p in POLICIES}
        if cases["stable"] != cases["last"]:
            raise ValueError("unobserved future altered a decision")
        blocks.append(dict(seed=seed, discovery=log, trajectory=locations(lab.future), cases=cases))
    return dict(blocks=blocks)


if __name__ == "__main__":
    result = run()
    with (ROOT/"timing_forecasts.json").open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
