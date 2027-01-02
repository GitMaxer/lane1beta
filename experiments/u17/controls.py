"""Insufficient rank, invalid manipulations, invisible alternatives and bypass."""
from collections import Counter
from .study import research, save
from .worlds import Lab

CASES = ("empty", "duplicate", "coupled", "axes", "bypass")


def run():
    rows = []
    for seed in range(17200, 17212):
        for fault in CASES:
            log, _ = research(Lab(seed, fault=fault))
            rows.append(dict(seed=seed, fault=fault, decision=log))
    summary = {k: dict(Counter(r["decision"]["state"] for r in rows if r["fault"] == k))
               for k in CASES}
    return dict(paired=rows, summary=summary, allocated=1532*len(rows))


if __name__ == "__main__":
    save("controls", run())
