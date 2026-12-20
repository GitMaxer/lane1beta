"""Measure alignment between gold stack labels and live State transitions.

This bypasses local-head training, but builds the exact production key bank from
the full pinned train split. Run only through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_v2_spec import in_capped_job
from ziwago.v2_spec.config import Config
from ziwago.v2_spec.data import load_cached_corpus
from ziwago.v2_spec.model import FrontierModel


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path("D:/Ziwago18-storage/v1_spec/annotated_ud2000.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not in_capped_job():
        parser.error("Run under tools/limited_run.py with RAM <=55% and CPU <=50%")
    output = PureWindowsPath(str(args.output))
    if output.drive.lower() != "d:" or not output.is_absolute() or output.suffix.lower() != ".json":
        parser.error("--output must be an absolute .json path on D:")
    if not args.cache.is_file() or not args.output.parent.is_dir() or args.output.exists():
        parser.error("Cache/output parent must exist and output must be new")

    corpus, corpus_report = load_cached_corpus(args.cache)
    from dataclasses import replace
    config = replace(Config.load(), automaton="manual", index_backend="exact")
    model = FrontierModel(config)
    training = model.fit(corpus["train"])
    report = {"schema": "ziwago-v2-gold-replay-alignment-1",
        "version": config.version, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete", "corpus": corpus_report,
        "training_documents": training["documents"], "N_mem": training["N_mem"],
        "memory_replay": training["memory_replay"],
        "gold_action_counts": training["local_learning"].get("gold_action_counts"),
        "sources": {str(path): sha256(path) for path in (
            Path(__file__), args.cache, ROOT / "ziwago/v2_spec/model.py",
            ROOT / "ziwago/v2_spec/state.py", ROOT / "ziwago/v2_spec/learning.py")}}
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({"output": str(args.output), "version": config.version,
        "N_mem": training["N_mem"], "memory_replay": training["memory_replay"]},
        ensure_ascii=False))


if __name__ == "__main__":
    main()
