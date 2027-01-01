"""Reissue all requests and compare every stored decision and score."""
import json
from pathlib import Path
from ..verify import check
from . import trials, reform, transfer, innovations, succession, library

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u10"


def verify():
    for name, run in (("trial10100", lambda: trials.run(10100)),
                      ("trial10200", lambda: trials.run(10200)),
                      ("reform", reform.run), ("transfer", transfer.run),
                      ("innovations", innovations.run),
                      ("succession", succession.run),
                      ("library", library.run)):
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        actual = json.loads(json.dumps(run(), allow_nan=False))
        check(actual, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    verify()
