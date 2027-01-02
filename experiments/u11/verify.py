"""Replay each measurement and compare even rejected outcomes."""
from importlib import import_module
import json
from pathlib import Path
from ..verify import check

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u11"
SERIES = ("paths", "mixtures", "grammar", "transfer", "challenge", "extrapolation", "cancellation")


def verify():
    for name in SERIES:
        expected = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
        run = import_module(f".{name}", __package__).run
        result = json.loads(json.dumps(run(), allow_nan=False))
        check(result, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    verify()
