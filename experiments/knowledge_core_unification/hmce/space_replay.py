"""Recompute all space experiments, including ordered rows, from the recorded seeds."""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

from . import (
    adaptive_probe,
    neighborhood_probe,
    quadratic_probe,
    reliability_probe,
    space_probe,
)

SERIES = (
    space_probe,
    adaptive_probe,
    neighborhood_probe,
    quadratic_probe,
    reliability_probe,
)
EVIDENCE = Path(__file__).with_name("evidence") / "spaces.json"


def record(probe, result):
    raw = json.dumps(
        result, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "seeds": list(probe.SEEDS),
        "sha256_json": sha256(raw).hexdigest(),
        **{k: v for k, v in result.items() if k != "runs"},
    }, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, help="optionally save per-trial results"
    )
    parser.add_argument("--series", choices=[m.__name__.split(".")[-1] for m in SERIES])
    args = parser.parse_args()
    directory = args.out_dir
    expected = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    failed = []
    for probe in SERIES:
        name = probe.__name__.split(".")[-1]
        if args.series and args.series != name:
            continue
        entry, raw = record(probe, probe.evaluate())
        if directory:
            with (directory / (name + ".json.gz")).open("xb") as file:
                file.write(gzip.compress(raw, mtime=0))
        ok = json.loads(json.dumps(entry)) == expected[name]
        print(name, entry["sha256_json"], "PASS" if ok else "DIFF", flush=True)
        if not ok:
            failed.append(name)
    if failed:
        raise SystemExit("Replay differs for " + ", ".join(failed))


if __name__ == "__main__":
    main()
