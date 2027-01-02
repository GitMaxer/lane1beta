"""Reproduce the fixed G11 series. No rewriting the reference results."""
import argparse
import json
from pathlib import Path
from . import demo, external, followup, search, transfer


ROOT = Path(__file__).resolve().parents[2]/"evidence"/"g11"


def compare(key, result):
    expected = json.loads((ROOT/(key+".json")).read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(result, allow_nan=False))
    if actual != expected:
        raise AssertionError(f"reproduction failed: {key}")
    print(key, "OK", flush=True)


def run(quakes=None):
    compare("demo", demo.run())
    compare("search", search.run())
    compare("transfer", transfer.run())
    compare("followup", followup.run())
    if quakes is None:
        print("quakes SKIP (supply --quakes)")
    else:
        compare("external", external.run(quakes))
        compare("spatial", followup.spatial(quakes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quakes")
    run(parser.parse_args().quakes)
