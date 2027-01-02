"""Reissue all panels and probes and verify every saved paired outcome."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from ..verify import check

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u14"
SERIES = ("diagnose", "policies", "operators", "regimes", "adapt")


def verify(volcano=None, quakes=None):
    if (volcano is None) != (quakes is None):
        raise ValueError("supply both pinned files")
    for name in (*SERIES, "spatial"):
        if name == "spatial" and volcano is None:
            print("spatial SKIPPED (supply --volcano and --quakes)")
            continue
        run = import_module("."+name, __package__).run
        value = run(volcano, quakes) if name == "spatial" else run()
        actual = json.loads(json.dumps(value, allow_nan=False))
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        check(actual, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--volcano", type=Path)
    parser.add_argument("--quakes", type=Path)
    verify(**vars(parser.parse_args()))
