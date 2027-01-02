"""Falsification when the apparatus, grammar or certification fails."""
from collections import Counter
from .study import research, save
from .worlds import Circuit

CASES = ("narrow", "sensors", "bypass", "alien", "steep")


def run():
    rows = []
    for seed in range(18200, 18212):
        for case in CASES:
            log, _ = research(Circuit(seed, case))
            rows.append(dict(seed=seed, case=case, decision=log))
    return dict(paired=rows, summary={k: dict(Counter(r["decision"]["state"]
                for r in rows if r["case"] == k)) for k in CASES})


if __name__ == "__main__":
    save("controls", run())
