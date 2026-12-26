#!/usr/bin/env python3
"""Compile or inspect a stage-only exact-organism candidate without the organism.

The live owner obtains the export with
``ziwago.organism.trainer_handoff.export_module(core, slot_id, plan)`` and
keeps the original runtime snapshot and independent acceptance plan. Any
external optimizer can return the exact named tensor mapping in that export.
This command uses no live tick, no runtime constructor and no evaluation cases.
"""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import json
from pathlib import Path
import sys
import tempfile
import os
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.organism.trainer_handoff import HandoffError, make_candidate, validate_candidate


def _save_new(path, artifact):
    path = Path(path)
    if path.exists():
        raise HandoffError("Refusing to overwrite an existing candidate")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".candidate-", suffix=".pt", dir=path.parent)
    os.close(fd)
    try:
        torch.save(artifact, temporary)
        os.link(temporary, path)  # same-filesystem, no overwrite race
    finally:
        os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make")
    make.add_argument("--export", required=True, type=Path)
    make.add_argument("--proposal", required=True, type=Path)
    make.add_argument("--learning-rule-id", required=True)
    make.add_argument("--live-refinement-mode", choices=("chemistry_gain_only", "same_rule_local"), required=True)
    make.add_argument("--pretrain-seconds", type=float, required=True)
    make.add_argument("--training-case-ids", required=True, type=Path, help="JSON list of fit IDs actually used")
    make.add_argument("--out", required=True, type=Path)
    check = sub.add_parser("verify")
    check.add_argument("--export", required=True, type=Path)
    check.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        exported = torch.load(args.export, map_location="cpu", weights_only=True)
        if args.command == "make":
            proposal = torch.load(args.proposal, map_location="cpu", weights_only=True)
            ids = json.loads(args.training_case_ids.read_text(encoding="utf-8"))
            candidate = make_candidate(exported, proposal, learning_rule_id=args.learning_rule_id,
                live_refinement_mode=args.live_refinement_mode, pretrain_seconds=args.pretrain_seconds,
                training_case_ids=ids)
            _save_new(args.out, candidate)
        else:
            candidate = torch.load(args.candidate, map_location="cpu", weights_only=True)
            validate_candidate(exported, candidate)
        print(json.dumps({"status": candidate["status"], "manifest": candidate["manifest"],
                          "original_runtime_sha256": candidate["organism_runtime_sha256"],
                          "live_import_performed": False, "assimilation_claimed": False}, ensure_ascii=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"status": "REJECTED", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
