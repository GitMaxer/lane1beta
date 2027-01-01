"""Replay initial, follow-up and source-rotation results, including missed goals."""
from pathlib import Path
import json
from ..verify import check
from . import evolve, questions, partition, rotation

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u04"


def verify():
    if not __debug__:
        raise ValueError("use Python without -O")
    for mod in (evolve, questions, partition, rotation):
        name = mod.__name__.rsplit(".", 1)[-1]
        measured = json.loads(json.dumps(mod.run(), allow_nan=False))
        expected = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
        check(measured, expected, name)
        print(f"{name} OK", flush=True)


if __name__ == "__main__":
    verify()
