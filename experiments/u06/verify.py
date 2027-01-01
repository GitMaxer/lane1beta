"""Reproduce all registered outcomes, including the negative controls."""
import json
from pathlib import Path
from ..verify import check
from . import separate, replication, recheck, gas

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u06"


def verify():
    if not __debug__:
        raise ValueError("verification requires Python without -O")
    for module in (gas, separate, replication, recheck):
        name = module.__name__.rsplit(".", 1)[-1]
        measured = json.loads(json.dumps(module.run(), allow_nan=False))
        expected = json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))
        check(measured, expected, name)
        if module is separate:
            original = measured
        if module is replication:
            for key in ("old", "fresh"):
                for budget in ("16", "32"):
                    check(measured["summary"][key][budget]["full"]["at_seed"],
                          original[key][budget]["directed"]["at_seed"], key)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    verify()
