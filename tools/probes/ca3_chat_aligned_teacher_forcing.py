#!/usr/bin/env python3
"""Capture the live chat start state, then replay the gold prefix from it.

This avoids a diagnostic mismatch: teacher forcing is initialized from the
exact query vector and branch state captured immediately before chat's first
mesh decoder step. One Dolly pair is trained on a fresh v20 organism. Outputs
are evidence, not acceptance gates. Run through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROBE_DIR = str(Path(__file__).resolve().parent)
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

from mesh_contextual_v2_p3_context_ablation import _select_pairs  # noqa: E402


def _top_row(core, token_ids, logits, target_id: int | None, context: dict,
             spike_count: float, position: int, prefix: list[int]) -> tuple[dict, Any]:
    import torch

    logits = logits.detach().float()
    probabilities = torch.softmax(logits, dim=0)
    top_indices = torch.topk(probabilities, k=min(5, probabilities.numel())).indices
    top5 = [{
        "token": core.decode_token(int(token_ids[int(index)])),
        "probability": float(probabilities[int(index)]),
    } for index in top_indices.tolist()]
    rank = None
    target_probability = None
    if target_id is not None and int(target_id) in token_ids:
        target_index = token_ids.index(int(target_id))
        rank = int((logits > logits[target_index]).sum().item()) + 1
        target_probability = float(probabilities[target_index])
    return ({
        "position": int(position),
        "prefix_length": len(prefix),
        "prefix_text": core.decode_tokens(prefix),
        "gold_token": core.decode_token(int(target_id)) if target_id is not None else None,
        "gold_rank": rank,
        "gold_probability": target_probability,
        "top1": top5[0]["token"] if top5 else None,
        "top5": top5,
        "entropy_nats": float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()),
        "max_probability": float(probabilities.max()) if probabilities.numel() else 0.0,
        "vocabulary_size": len(token_ids),
        "ca3_trace_status": context.get("ca3_trace_status"),
        "ca3_cue_available": bool(context.get("ca3_cue_available", False)),
        "ca3_norm": float(context.get("ca3_norm", 0.0)),
        "spike_count": float(spike_count),
    }, probabilities.detach().cpu().clone())


def _run_condition(assistant, prompt: str, target_ids: list[int], enabled: bool,
                   max_tokens: int) -> dict[str, Any]:
    import torch

    core = assistant.organism
    base_flag = bool(getattr(core, "apical_feedback_enabled", False))
    try:
        core.apical_feedback_enabled = bool(enabled)
        with assistant.evaluation_context():
            original = core._language_token_distribution
            captured = {"query": None, "initial_state": None, "rows": [], "probabilities": []}

            def capture_live_step(q_vec, prefix, position, *args, **kwargs):
                if captured["initial_state"] is None:
                    captured["query"] = q_vec.detach().clone()
                    captured["initial_state"] = core.export_language_dynamic_state(
                        include_synapse_matrices=False)
                output = original(q_vec, prefix, position, *args, **kwargs)
                token_ids, logits, mesh_out, _l5 = output
                context = dict(getattr(core, "_last_mesh_context", {}))
                row, probs = _top_row(
                    core, token_ids, logits,
                    target_ids[position] if position < len(target_ids) else None,
                    context, float(mesh_out.spike_count_window.sum()),
                    int(position), list(prefix))
                captured["rows"].append(row)
                captured["probabilities"].append(probs)
                return output

            had_instance = "_language_token_distribution" in vars(core)
            prior_instance = vars(core).get("_language_token_distribution")
            core._language_token_distribution = capture_live_step
            try:
                chat_result = assistant.chat(prompt, max_tokens=max_tokens)
            finally:
                if had_instance:
                    core._language_token_distribution = prior_instance
                else:
                    delattr(core, "_language_token_distribution")

            if captured["initial_state"] is None:
                raise RuntimeError("chat() did not reach the mesh token decoder.")

            # Replay the gold target sequence from the exact initial state and
            # query vector seen by chat's first free-run decoder invocation.
            dynamic_state = captured["initial_state"]
            teacher_rows = []
            teacher_probabilities = []
            for position, target_id in enumerate(target_ids):
                if position >= core.dendritic_plateau_readout.max_pos:
                    break
                core.load_language_dynamic_state(dynamic_state)
                prefix = target_ids[:position]
                token_ids, logits, mesh_out, _l5 = original(
                    captured["query"], prefix, position)
                context = dict(getattr(core, "_last_mesh_context", {}))
                row, probs = _top_row(
                    core, token_ids, logits, int(target_id), context,
                    float(mesh_out.spike_count_window.sum()), position, prefix)
                teacher_rows.append(row)
                teacher_probabilities.append(probs)
                dynamic_state = core.export_language_dynamic_state(
                    include_synapse_matrices=False)

            alignment = []
            for position, (free_prob, teacher_prob) in enumerate(zip(
                    captured["probabilities"], teacher_probabilities)):
                difference = (free_prob - teacher_prob).abs()
                alignment.append({
                    "position": position,
                    "free_prefix": captured["rows"][position]["prefix_text"],
                    "teacher_prefix": core.decode_tokens(target_ids[:position]),
                    "free_top1": captured["rows"][position]["top1"],
                    "teacher_top1": teacher_rows[position]["top1"],
                    "free_gold_rank": captured["rows"][position]["gold_rank"],
                    "teacher_gold_rank": teacher_rows[position]["gold_rank"],
                    "probability_tvd": float(0.5 * difference.sum()),
                    "probability_max_abs_delta": float(difference.max()),
                })

            actual_trace = list(chat_result.get("token_evidence_trace", []))
            free_run = {
                "text": str(chat_result.get("pure_weight_generated_response", "")),
                "finish_reason": chat_result.get("generation_finish_reason"),
                "generated_tokens": int(chat_result.get("generated_tokens_count", 0)),
                "grounded_passive_diagnostic": chat_result.get("grounded"),
                "mesh_winners": [{
                    "position": int(entry.get("position", -1)),
                    "winner": (core.decode_token(int(entry["winner"]))
                               if entry.get("winner") is not None else None),
                    "ca3_context": dict((entry.get("context") or {})),
                    "spike_count": float(entry.get("spike_count", 0.0)),
                } for entry in actual_trace],
                "first_decoder_rows": captured["rows"],
            }
            ranks = [row["gold_rank"] for row in teacher_rows if row["gold_rank"] is not None]
            teacher_forced = {
                "positions_scored": len(teacher_rows),
                "gold_top1_hits": sum(row["gold_rank"] == 1 for row in teacher_rows),
                "gold_top5_hits": sum(row["gold_rank"] is not None and row["gold_rank"] <= 5
                                       for row in teacher_rows),
                "gold_rank_median": statistics.median(ranks) if ranks else None,
                "gold_rank_first": teacher_rows[0]["gold_rank"] if teacher_rows else None,
                "rows": teacher_rows,
            }
            return {
                "ca3_enabled": bool(enabled),
                "free_run": free_run,
                "teacher_forced": teacher_forced,
                "free_vs_gold_prefix_alignment": alignment,
            }
    finally:
        core.apical_feedback_enabled = base_flag


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "ca3_chat_aligned_teacher_forcing_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("Aligned start-token probe must start without a checkpoint.")
    train_item, _ = _select_pairs(core)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_ca3_chat_aligned_probe",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    baseline = _run_condition(assistant, train_item["prompt"], train_item["response_ids"],
                              False, args.max_tokens)
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1,
        training_modules=["spiking", "dendritic", "hippocampus"])
    on = _run_condition(assistant, train_item["prompt"], train_item["response_ids"],
                        True, args.max_tokens)
    off = _run_condition(assistant, train_item["prompt"], train_item["response_ids"],
                         False, args.max_tokens)

    report = {
        "schema": "ziwago.ca3_chat_aligned_teacher_forcing.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "train_pair": {
            "line_1based": train_item["line"],
            "sha256": train_item["sha256"],
            "prompt": train_item["prompt"],
            "reference_response": train_item["response"],
            "response_token_count": len(train_item["response_ids"]),
        },
        "training": {key: value for key, value in training.items() if key != "organism"},
        "baseline_before_training": baseline,
        "ca3_on": on,
        "ca3_off": off,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training": {key: training.get(key) for key in (
            "tokens_trained", "dendritic_pairs_trained", "hippocampal_episodes_trained",
            "episode_trace_registrations")},
        "baseline_before_training": {
            "free_text": baseline["free_run"]["text"],
            "free_finish": baseline["free_run"]["finish_reason"],
            "first_gold_rank": baseline["teacher_forced"]["gold_rank_first"],
            "median_gold_rank": baseline["teacher_forced"]["gold_rank_median"],
            "gold_top1_hits": baseline["teacher_forced"]["gold_top1_hits"],
            "gold_top5_hits": baseline["teacher_forced"]["gold_top5_hits"],
        },
        "ca3_on": {
            "free_text": on["free_run"]["text"],
            "free_finish": on["free_run"]["finish_reason"],
            "teacher_first_top1": on["teacher_forced"]["rows"][0]["top1"],
            "teacher_first_rank": on["teacher_forced"]["gold_rank_first"],
            "teacher_median_rank": on["teacher_forced"]["gold_rank_median"],
            "teacher_top1_hits": on["teacher_forced"]["gold_top1_hits"],
            "alignment": on["free_vs_gold_prefix_alignment"][:3],
        },
        "ca3_off": {
            "free_text": off["free_run"]["text"],
            "free_finish": off["free_run"]["finish_reason"],
            "teacher_first_top1": off["teacher_forced"]["rows"][0]["top1"],
            "teacher_first_rank": off["teacher_forced"]["gold_rank_first"],
            "teacher_median_rank": off["teacher_forced"]["gold_rank_median"],
            "teacher_top1_hits": off["teacher_forced"]["gold_top1_hits"],
            "alignment": off["free_vs_gold_prefix_alignment"][:3],
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
