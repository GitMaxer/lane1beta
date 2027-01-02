"""Replay all recorded outcomes. Only wall-clock times are machine-specific."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from ..verify import check

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u12"
SERIES = ("frontier", "tiles", "replay", "generation", "geometry", "observer", "cost", "stability", "external")


def verify(csv=None):
    if not __debug__:
        raise ValueError("use Python without -O")
    for name in SERIES:
        if name == "external" and csv is None:
            print("external SKIPPED (supply --mpg mpg.csv)")
            continue
        run = import_module("."+name, __package__).run
        data = run(csv) if name == "external" else run()
        got = json.loads(json.dumps(data, allow_nan=False))
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        if name in ("frontier", "tiles", "cost", "stability"):
            for record in (got, expected):
                record.pop("seconds")
        check(got, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpg", type=Path)
    verify(parser.parse_args().mpg)
