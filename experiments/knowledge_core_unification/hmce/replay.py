"""Recompute the three HMCE receipts and compare them to the published rows."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import torch

from . import benchmark, ca3_probe, mesh_probe

HERE = Path(__file__).parent


def main():
    torch.set_num_threads(1)
    with gzip.open(HERE / "evidence" / "rows.json.gz", "rt") as f:
        archived = json.load(f)
    for name, run in (
        ("retrieval", benchmark.evaluate),
        ("mesh", lambda: mesh_probe.probe(HERE.parent / "blue_path_native")),
        ("ca3", ca3_probe.evaluate),
    ):
        observed = json.loads(json.dumps(run(), allow_nan=False))
        if observed != archived[name]:
            raise RuntimeError(
                f"{name} receipt mismatch. Check per-row data and runtime versions."
            )
        print(name, "exact replay")


if __name__ == "__main__":
    main()
