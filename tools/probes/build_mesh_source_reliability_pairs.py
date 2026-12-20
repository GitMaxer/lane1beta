#!/usr/bin/env python3
"""Build trajectory-outcome rows with target-state matching enforced by readiness."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.evaluation.mesh_source_reliability import (
    assess_source_reliability_fit,
    build_same_state_source_pairs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prompt-family",
        help="Reviewed semantic family label; without it, pair hash is an unverified grouping proxy.")
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    heldout = report.get("heldout_pair") or {}
    pair_hash = str(heldout.get("sha256") or "")
    if not pair_hash:
        raise SystemExit("Input report has no heldout_pair.sha256")
    group_id = (str(args.prompt_family) if args.prompt_family else
                "pair:" + hashlib.sha256(pair_hash.encode("utf-8")).hexdigest())
    group_identity = "semantic_family" if args.prompt_family else "pair_proxy"
    rows = build_same_state_source_pairs(
        report, prompt_group_id=group_id, group_identity=group_identity)
    readiness = assess_source_reliability_fit(rows)
    output = {
        "schema": "ziwago.mesh_source_reliability_dataset.v1",
        "source_report": str(args.input),
        "checkpoint_loaded": bool(report.get("checkpoint_loaded", False)),
        "rows": rows,
        "readiness": readiness,
        "behavior_changed": False,
        "decoder_logits_changed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output), "rows": len(rows),
        "sources": sorted({row["source"] for row in rows}),
        "readiness": readiness,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
