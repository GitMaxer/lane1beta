#!/usr/bin/env python3
"""Compare full learned-vocabulary ranks with the TDR shortlist on one gold prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--case-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    cases_raw = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = cases_raw.get("cases", cases_raw) if isinstance(cases_raw, dict) else cases_raw
    case = cases[args.case_index]
    prompt = str(case.get("prompt", case.get("question", "")))
    reference = str(case.get("reference", case.get("response", case.get("answer", ""))))
    if not prompt or not reference:
        raise SystemExit("Selected case needs a prompt and a non-empty gold reference.")

    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=4,
        seed=20261120, runtime_version=20)
    core = assistant.organism
    full = core.teacher_forced_likelihood(prompt, reference, top_k=5, use_tdr=False)
    tdr = core.teacher_forced_likelihood(prompt, reference, top_k=5, use_tdr=True)
    full_rows = full.get("token_rank_trace", [])
    tdr_rows = tdr.get("token_rank_trace", [])
    comparison = []
    for full_row, tdr_row in zip(full_rows, tdr_rows):
        comparison.append({
            "position": full_row.get("position"),
            "gold_token_id": full_row.get("gold_token_id"),
            "gold_token": full_row.get("gold_token"),
            "full_vocab_size": full_row.get("learned_vocab_count"),
            "full_vocab_target_rank": full_row.get("target_rank_in_evaluated_distribution"),
            "full_vocab_top5": full_row.get("top5_tokens"),
            "tdr_candidate_count": tdr_row.get("candidate_count"),
            "target_in_tdr": tdr_row.get("target_in_candidates"),
            "tdr_target_rank": tdr_row.get("target_rank_in_evaluated_distribution"),
            "tdr_top5": tdr_row.get("top5_tokens"),
            "tdr_mode": tdr_row.get("tdr_mode"),
        })
    result = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "case_index": args.case_index,
        "prompt": prompt,
        "reference": reference,
        "provenance": case.get("provenance"),
        "full_vocab": {key: full.get(key) for key in
                       ("available", "reason", "token_count", "nll_sum", "mean_nll",
                        "top1_accuracy", "top_k_accuracy", "candidate_misses",
                        "token_errors", "termination")},
        "tdr": {key: tdr.get(key) for key in
                ("available", "reason", "token_count", "nll_sum", "mean_nll",
                 "top1_accuracy", "top_k_accuracy", "candidate_misses", "token_errors",
                 "termination")},
        "full_vocab_token_rank_trace": full_rows,
        "tdr_token_rank_trace": tdr_rows,
        "position_comparison": comparison,
        "same_checkpoint_same_prompt_gold_prefix": True,
        "measurement_note": (
            "Each pass runs under teacher forcing and evaluation_context. Full-vocabulary and "
            "TDR outputs are measured in separate restored passes; target rank is the rank "
            "within the evaluated distribution, with ties sharing the first strict rank."
        ),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "case_index": args.case_index,
        "full_vocab_mean_nll": full.get("mean_nll"),
        "tdr_mean_nll": tdr.get("mean_nll"),
        "full_vocab_top1": full.get("top1_accuracy"),
        "tdr_top1": tdr.get("top1_accuracy"),
        "tdr_candidate_misses": tdr.get("candidate_misses"),
        "positions": len(comparison),
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)
    return 0 if full.get("available") and tdr.get("available") else 2


if __name__ == "__main__":
    raise SystemExit(main())
