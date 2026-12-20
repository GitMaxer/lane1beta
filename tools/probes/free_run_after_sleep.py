#!/usr/bin/env python3
"""Evaluate a current v20 candidate on held-out prompts after one sleep cycle."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import torch

from ziwago_assistant import ZiwagoBiologicalSNNAssistant


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_clarification(result: dict) -> bool:
    passport = result.get("response_passport") or {}
    zone = str(passport.get("proportional_gate_zone", ""))
    return bool(result.get("active_inference_clarification_triggered")
                or zone == "ZONE_3_UNKNOWN_CLARIFY")


def _normalize_answer(text: str) -> list[str]:
    text = str(text).lower()
    text = re.sub(r"[^0-9a-z\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return text.split()


def _token_f1(prediction: str, reference: str) -> float:
    predicted, expected = _normalize_answer(prediction), _normalize_answer(reference)
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum(min(predicted.count(token), expected.count(token))
                  for token in set(predicted))
    if not overlap:
        return 0.0
    precision, recall = overlap / len(predicted), overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261120)
    args = parser.parse_args()
    if args.cases < 1 or args.max_tokens < 1:
        parser.error("--cases and --max-tokens must be positive")
    checkpoint, acceptance_path = Path(args.checkpoint), Path(args.acceptance)
    if not checkpoint.is_file() or not acceptance_path.is_file():
        parser.error("checkpoint and acceptance files must exist")
    cases = json.loads(acceptance_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        parser.error("acceptance must be a nonempty JSON array")

    torch.set_num_threads(4)
    checkpoint_sha = sha256_file(checkpoint)
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=checkpoint, workers=1, cpu_threads=4,
        seed=args.seed, expected_checkpoint_sha256=checkpoint_sha,
        runtime_version=20)
    runtime, core = assistant.genesis, assistant.organism
    sleep = runtime.sleep_cycle(wave_idx=0, requested=True)

    rows = []
    for case in cases[:args.cases]:
        prompt = str(case["prompt"])
        # Separate the token model from response-policy fallback. This path
        # uses the current weights directly, without clarification/grounding
        # gates, so a template refusal cannot masquerade as neural generation.
        raw_started = time.perf_counter()
        with assistant.evaluation_context():
            prompt_ids = core.encode_text(prompt)
            q_vec = core.compute_stimulus_vec64(prompt_ids)
            core._prepare_language_sequence(q_vec)
            raw_ids, _, _ = core._synthesize_single_beam_from_weights_only(
                q_vec, q_vec, (0, 0), max_tokens=args.max_tokens,
                use_ngrams=False)
            raw_response = core.decode_tokens(raw_ids).strip()
        raw_latency = time.perf_counter() - raw_started
        reference = str(case.get("reference", ""))

        started = time.perf_counter()
        with assistant.evaluation_context():
            result = core.pure_neural_generate_response(
                prompt, max_tokens=args.max_tokens, use_ngrams=False,
                enable_active_inference=False, enable_episode_chain=False)
        response = str(result.get("pure_weight_generated_response", ""))
        passport = result.get("response_passport") or {}
        rows.append({
            "prompt": prompt,
            "family_id": str(case.get("family_id", "")),
            "reference": str(case.get("reference", "")),
            "raw_neural_response": raw_response,
            "raw_neural_tokens": len(raw_ids),
            "raw_neural_eos": bool(raw_ids and int(raw_ids[-1]) == int(core.eos_token_id)),
            "raw_exact_match": _normalize_answer(raw_response) == _normalize_answer(reference),
            "raw_token_f1": _token_f1(raw_response, reference),
            "raw_neural_latency_seconds": round(raw_latency, 3),
            "response": response,
            "clarification_fallback": is_clarification(result),
            "endogenous_think": bool(result.get("endogenous_cortical_think_triggered", False)),
            "generation_kind": str(result.get("ngrams_mode", "")),
            "proportional_gate_zone": str(passport.get("proportional_gate_zone", "")),
            "natural_eos": bool(result.get("stopped_naturally_by_son_eos", False)),
            "generated_tokens": int(result.get("generated_tokens_count", 0)),
            "ca3_resonance": result.get("ca3_top1_resonance"),
            "latency_seconds": round(time.perf_counter() - started, 3),
        })

    print(json.dumps({
        "schema": "ziwago.v20_free_run_after_sleep.v1",
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha,
        "acceptance": str(acceptance_path.resolve()),
        "cases_requested": args.cases,
        "cases_run": len(rows),
        "sleep_cycle": sleep,
        "sleep_phase_after": str(core.chemistry.phase),
        "awake_after_sleep_cycle": bool(core.chemistry.is_awake),
        "clarification_fallbacks": sum(int(row["clarification_fallback"]) for row in rows),
        "natural_eos_stops": sum(int(row["natural_eos"]) for row in rows),
        "raw_neural_eos_stops": sum(int(row["raw_neural_eos"]) for row in rows),
        "raw_exact_match_rate": sum(int(row["raw_exact_match"]) for row in rows) / max(1, len(rows)),
        "raw_mean_token_f1": sum(float(row["raw_token_f1"]) for row in rows) / max(1, len(rows)),
        "evaluation_note": "raw_neural_response bypasses response-policy fallback; response includes the normal policy path",
        "rows": rows,
    }, ensure_ascii=False, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
