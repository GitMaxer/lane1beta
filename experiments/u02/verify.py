"""Recompute all 02 panels, including the two exploratory studies."""
import json
from pathlib import Path
from experiments.verify import check
from . import acquire, diagnosis, reconstruct, strata, rare

DATA = Path(__file__).resolve().parents[2] / "evidence" / "u02"


def compare(panel, actual):
    expected = json.loads((DATA / (panel + ".json")).read_text(encoding="utf-8"))
    check(json.loads(json.dumps(actual, allow_nan=False)), expected, panel)
    print(f"{panel} OK", flush=True)


def main():
    if not __debug__:
        raise ValueError("use Python without optimization")
    for task, result in reconstruct.run().items():
        compare(task, result)
    compare("diagnosis", diagnosis.run())
    compare("acquire", acquire.run())
    compare("strata", strata.run())
    compare("rare", rare.run())


if __name__ == "__main__":
    main()
