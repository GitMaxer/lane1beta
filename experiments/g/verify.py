"""Read-only reproduction. Only compare decisions, never absolute wall-clock time."""
import argparse
import json
from pathlib import Path
from . import search, drum, followup, snapshot, native, external, hierarchy, habitat, stream

ROOT = Path(__file__).resolve().parents[2]/"evidence"/"g"


def check(key, data, *, part=None):
    expected = json.loads((ROOT/(key+".json")).read_text(encoding="utf-8"))
    if part is not None:
        expected = expected[part]
    actual = json.loads(json.dumps(data, allow_nan=False))
    if actual != expected:
        raise AssertionError(f"reproduction failed: {key}")
    print(key, "OK", flush=True)


def run(geo=None, checkout=None):
    check("hierarchy", hierarchy.run())
    check("habitat", habitat.run())
    check("search", search.study())
    check("drum", drum.run())
    check("stream", stream.run())
    metrics, paired = followup.compare()
    check("followup", dict(metrics=metrics, transfer=followup.transfer(), paired=paired))
    check("snapshot", snapshot.run(), part="validation")
    perf = snapshot.timings()
    if not perf["unchanged"] or perf["new_decodes"] != 0 or perf["disabled"] != 2:
        raise AssertionError("cache invalidation failure")
    print("new timing sample", json.dumps(perf), flush=True)
    if geo:
        check("external", external.run(geo))
    else:
        print("external SKIP (supply --quakes)")
    if checkout:
        check("native", native.run(checkout))
    else:
        print("native SKIP (supply --nkb3)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quakes")
    parser.add_argument("--nkb3")
    args = parser.parse_args()
    run(args.quakes, args.nkb3)
