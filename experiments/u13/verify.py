"""Recompute all paired outcomes, transfer screens, intervals and controls."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from ..verify import check
from .stress import interval

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u13"
SERIES = ("study", "transfer", "stress", "replay", "spatial")


def verify(volcano=None, quakes=None):
    if not __debug__:
        raise ValueError("use Python without -O")
    if (volcano is None) != (quakes is None):
        raise ValueError("supply both pinned files")
    for name in SERIES:
        if name == "spatial" and volcano is None:
            print("spatial SKIPPED (supply --volcano and --quakes)")
            continue
        run = import_module("."+name, __package__).run
        data = run(volcano, quakes) if name == "spatial" else run()
        got = json.loads(json.dumps(data, allow_nan=False))
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        check(got, expected, name)
        if name == "transfer":
            print("transfer interval", interval(got["paired"], 4, 7))
        print(name, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--volcano", type=Path)
    parser.add_argument("--quakes", type=Path)
    verify(**vars(parser.parse_args()))
