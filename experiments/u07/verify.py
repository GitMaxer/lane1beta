"""Re-run paired trials from their seeds and compare every stored outcome."""
import argparse
import json
from pathlib import Path
from ..verify import check
from . import formulas, shared, trees, stress, extension, probes

ROOT = Path(__file__).resolve().parents[2] / "evidence" / "u07"


def verify(path=None):
    if not __debug__:
        raise ValueError("verification requires Python without -O")
    for module in (formulas, shared, stress, extension, probes, trees):
        name = module.__name__.rsplit(".", 1)[-1]
        if module is trees and path is None:
            print("trees SKIPPED (supply --trees trees.csv)")
            continue
        result = module.run(path) if module is trees else module.run()
        observed = json.loads(json.dumps(result, allow_nan=False))
        expected = json.loads((ROOT / (name+".json")).read_text(encoding="utf-8"))
        check(observed, expected, name)
        print(name, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=Path)
    verify(parser.parse_args().trees)
