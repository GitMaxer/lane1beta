"""Recompute all evidence. An experimental miss must replay like a success."""
import json
from pathlib import Path
from ..verify import check
from . import growth, scales, followup, isolate, matched

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u03"


def verify():
    if not __debug__:
        raise ValueError("use Python without -O")
    for name, run in (("scales", scales.run), ("growth", growth.run),
                      ("followup", followup.run), ("isolate", isolate.run),
                      ("matched", matched.run)):
        result = json.loads(json.dumps(run(), allow_nan=False))
        target = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
        check(result, target, name)
        print(f"{name} OK", flush=True)


if __name__ == "__main__":
    verify()
