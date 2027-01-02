"""Concealed change times. Policy sees the current check, never the shift time."""
import json
import numpy as np
from hkb import LivingBook, LiveMonitor, Sample, Source, setting
from hkb.experimental import locations
from .study import research, ROOT
from .worlds import Lab

CASES = ("stable", "edge_a", "edge_b", "edge_random", "reverse", "offset", "return", "meter")
METHODS = ("previous", "separate", "dense")


def change_time(seed):
    return int(np.random.default_rng([seed, 2101]).integers(1, 32))


def condition(lab, case, time):
    start = change_time(lab.seed)
    if case == "return" and 8 <= time < 24 or case == "reverse" and time >= start:
        return {"reverse": lab.seed % 3}, 0.
    if case.startswith("edge") and time >= (start if case == "edge_random" else 8):
        which = {"edge_a": 0, "edge_b": 1, "edge_random": lab.seed % 2}[case]
        return {"cut": tuple(np.argwhere(lab.edges != 0)[which])}, 0.
    if case == "offset" and time >= start:
        rng = np.random.default_rng([lab.seed, 141])
        return {}, float(rng.choice([-1., 1.])*rng.uniform(.24, 1.45))
    return {}, 0.


def execute(lab, case, book, key, plan, method):
    path = locations(lab.future)
    times = (np.linspace(0, 31, 10).round().astype(int).tolist()
             if method == "dense" else list(range(0, 32, 4)))
    monitor = LiveMonitor(book, key, path, reserve=12-len(times), distinguish=method!="previous")

    def observe(block, channel, point):
        action, delta = condition(lab, case, times[block])
        if case == "meter" and block == 2 and channel == 0:
            delta += 3.
        if point in path:
            raise ValueError("target exposure")
        value = lab.goal((setting(*point),), **action)[0]+delta
        return Sample.read(Source(f"independent.{block}.{channel}"), [point], [value],
                           mode=lab.setup.mode)

    for i, t in enumerate(times):
        stop = times[i+1] if i+1 < len(times) else 32
        monitor.advance(i, stop-t, plan[t], observe, adaptive=True)
    count = sum(len(d.readings) for d in monitor.history)
    if count > 12:
        raise ValueError("budget exceeded")
    return dict(count=count, prediction=[v for d in monitor.history for v in d.prediction],
                checks=[dict(step=t, points=d.controls, values=d.readings,
                             decision=d.selected, offset=d.offset) for t, d in zip(times, monitor.history)])


def run():
    blocks = []
    for seed in range(17700, 17716):
        lab = Lab(seed)
        book = LivingBook()
        log, ruling = research(lab, book=book)
        settings = [(x, y) for x in range(32, 64) for y in range(32, 64)]
        indices = np.random.default_rng([seed, 557]).permutation(len(settings)).reshape(32, 32)
        plan = [tuple(settings[j] for j in row) for row in indices]
        cases = {case: {p: (execute(lab, case, book, ruling.key, plan, p) if ruling else
                        dict(count=0, prediction=[0.]*32, checks=[])) for p in METHODS}
                 for case in CASES}
        blocks.append(dict(seed=seed, discovery=log, trajectory=locations(lab.future), cases=cases))
    return dict(blocks=blocks)


if __name__ == "__main__":
    result = run()
    with (ROOT/"discrimination_forecasts.json").open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
