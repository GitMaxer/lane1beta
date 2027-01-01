"""Recompute all decisions, negative controls and held-out scores offline."""
import json
from pathlib import Path
from ..verify import check
from . import adaptive, routing, trials

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u09"


def verify():
    for name, run in (("trial9100", lambda: trials.run(9100)),
                      ("trial9200", lambda: trials.run(9200)),
                      ("routing", routing.run), ("adaptive", adaptive.run)):
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        actual = json.loads(json.dumps(run(), allow_nan=False))
        check(actual, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    verify()
