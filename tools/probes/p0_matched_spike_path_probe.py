#!/usr/bin/env python3
"""Run the matched present_fast/full-dwell probe on one checkpoint and case."""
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


def _sha256(path: Path) -> str:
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
    import torch.nn.functional as F
    torch.set_num_threads(4)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    from tools.probes.p0_matched_spike_path import matched_state_spike_path_probe

    raw = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = raw.get("cases", raw) if isinstance(raw, dict) else raw
    case = cases[args.case_index]
    prompt = str(case.get("prompt", case.get("question", "")))
    reference = str(case.get("reference", case.get("response", case.get("answer", ""))))
    if not prompt:
        raise SystemExit("Selected case needs a prompt.")

    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=4,
        seed=20261120, runtime_version=20)
    core = assistant.organism
    prompt_ids = core.encode_text(prompt)
    if not prompt_ids:
        raise SystemExit("Prompt has no learned token IDs.")
    with core.evaluation_context():
        q_raw = core.compute_stimulus_vec64(prompt_ids)
        q_vec, _, _ = core._prepare_language_query(
            prompt, q_raw, use_ngrams=core.use_ngrams)
        syntax_context, _ = core.ba44_syntax_bridge.snn_frame_context(
            q_vec, [], core.decode_token, core.get_vec64)
        syntax_query = F.normalize(
            q_vec + float(getattr(core, "ba44_syntax_gain", 0.0)) * syntax_context.to(q_vec),
            p=2, dim=0)
        token_input = core._transmit_temporal_vector(
            F.normalize(syntax_query + syntax_query, p=2, dim=0))
        core._language_token_distribution(q_vec, [], 0, use_tdr=True)
        report = getattr(core, "_last_tdr_report", {})
        report = dict(report) if isinstance(report, dict) else {}
        candidate_ids = [int(token_id) for token_id in report.get("selected_tokens", [])]

    gold_ids = core.encode_text(reference) if reference else []
    gold_first = int(gold_ids[0]) if gold_ids else None
    target_in_shortlist = gold_first in candidate_ids if gold_first is not None else None
    if not candidate_ids:
        raise SystemExit("TDR returned no selected tokens for position 0.")
    result = matched_state_spike_path_probe(
        core, token_input, candidate_ids, concepts=[],
        target_token_id=gold_first if target_in_shortlist else None,
    )
    result.update({
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "case_index": args.case_index,
        "prompt": prompt,
        "reference": reference,
        "provenance": case.get("provenance"),
        "gold_first_token_id": gold_first,
        "gold_first_token": core.decode_token(gold_first) if gold_first is not None else None,
        "gold_first_in_tdr_shortlist": target_in_shortlist,
        "tdr_report": report,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "route_ids_match": result["route_ids_match"],
        "full_dwell_ticks": result["full_dwell_tick_count"],
        "gold_first_in_shortlist": target_in_shortlist,
        "fast_top1": result["arms"]["present_fast"]["projector_top1"],
        "full_top1": result["arms"]["full_dwell"]["projector_top1"],
        "fast_permutation_changes_top1": result["arms"]["present_fast"][
            "spike_permutation_changed_top1"],
        "full_permutation_changes_top1": result["arms"]["full_dwell"][
            "spike_permutation_changed_top1"],
        "output": str(args.output),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
