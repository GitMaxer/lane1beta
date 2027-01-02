"""U17 forecasts and independent controls only. No hidden target access."""
import json
import numpy as np
from hkb import LivingBook, setting
from hkb.experimental import locations
from .study import research, ROOT
from .chronology import commit
from .worlds import Lab

CASES = ("stable", "startup", "midway", "return", "edge", "meter", "outside", "after")
METHODS = ("frozen", "before", "live")


def regime(lab, case, tick):
    if tick < 0:
        return {}, 0.
    if ((case == "startup") or (case == "midway" and tick >= 2)
            or (case == "return" and tick in (1, 2))):
        return {"reverse": lab.seed % 3}, 0.
    if case == "edge" and tick >= 1:
        return {"cut": tuple(np.argwhere(lab.edges != 0)[lab.seed % 2])}, 0.
    if case == "outside" and tick >= 2:
        return {}, 1.7
    return {}, 0.


def block(seed):
    lab = Lab(seed)
    book = LivingBook()
    log, ruling = research(lab, book=book)
    path = locations(lab.future)
    cases = {}
    for case in CASES:
        def measure(tick, channel, point):
            if point in path:
                raise ValueError("reserved for scoring")
            changes, offset = regime(lab, case, tick)
            if case == "meter" and tick == 2 and channel == 0:
                offset += 4.
            return float(lab.goal((setting(*point),), **changes)[0]+offset)

        if ruling is None:
            cases[case] = {m: dict(prediction=[0.]*32, choices=[None]*4, log=[]) for m in METHODS}
        else:
            cases[case] = commit(book, ruling.key, path, seed, measure)
    if cases["stable"] != cases["after"]:
        raise ValueError("late change leaked")
    if any(cases[c]["before"] != cases["stable"]["before"] for c in CASES):
        raise ValueError("before-deployment answers are not identical")
    return dict(seed=seed, discovery=log, trajectory=path, cases=cases)


def run():
    return dict(blocks=[block(s) for s in range(17300, 17316)])


if __name__ == "__main__":
    result = run()
    with (ROOT/"forecasts.json").open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
    print("Forecasts complete, hidden targets withheld")
