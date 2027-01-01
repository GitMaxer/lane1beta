"""Replay both protocols, including the primary loss and the extra target panels."""
import json
from pathlib import Path
from ..verify import check
from . import acquire, guard

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u05"


def verify():
    if not __debug__:
        raise ValueError("use Python without -O")
    for name, run in (("controls", acquire.controls), ("acquire", acquire.run), ("guard", guard.run)):
        measured = json.loads(json.dumps(run(), allow_nan=False))
        expected = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
        check(measured, expected, name)
        if name == "acquire":
            primary = measured["ud"]["totals"]
        if name == "guard":
            for policy in acquire.POLICIES:
                row = measured["primary"][policy]["mean"]
                assert row["baseline"] == primary[policy]["mean"][0]["errors"]
                assert row["proposed"] == primary[policy]["mean"][2]["errors"]
                assert abs(row["applied"]-row["baseline"]+row["fixed"]-row["spoiled"]) < 1e-8
        print(name, "OK", flush=True)


if __name__ == "__main__":
    verify()
