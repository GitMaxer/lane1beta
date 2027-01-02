"""Reissue all panels and probes and verify every saved paired outcome."""
from importlib import import_module
import json
from pathlib import Path
from ..verify import check

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u14"
SERIES = ("diagnose", "policies", "operators", "regimes", "adapt")


def verify():
    for name in SERIES:
        value = import_module("."+name, __package__).run()
        actual = json.loads(json.dumps(value, allow_nan=False))
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        check(actual, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    verify()
