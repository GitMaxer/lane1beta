#!/usr/bin/env python3
"""SUPERSEDED preliminary gold-prefix probe; do not use for chat comparisons.

This first version initialized teacher forcing outside ``assistant.chat()``.
It produced a different first winner (``hyd`` vs chat's ``periods``), so its
teacher-forced ranks are not aligned to the real generation start state. The
corrected probe captures the query and dynamic state inside chat:
``ca3_chat_aligned_teacher_forcing.py``. This file remains only to document
that diagnostic mismatch. Run through tools/limited_run.py if reproducing it.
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


def _teacher_forced(assistant, prompt: str, target_ids: list[int], enabled: bool) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    core = assistant.organism
    base_flag = bool(getattr(core, "apical_feedback_enabled", False))
    try:
        core.apical_feedback_enabled = bool(enabled)
        with assistant.evaluation_context():
            core.last_token_evidence_trace = []
            core.spiking_language_loop.last_spike_raster = torch.empty(
                (0, core.moe_cortex.n_columns))
            core._online_dopamine_imprint_from_user(prompt)
            prompt_ids = core.encode_text(prompt)
            q_raw = core.compute_stimulus_vec64(prompt_ids)
            q_vec, poles, _ = core._prepare_language_query(
                prompt, q_raw, use_ngrams=False, fast=True)
            if len(poles) > 1:
                q_vec = F.normalize(torch.stack([
                    F.normalize(pole.to(q_vec), p=2, dim=0) for pole in poles
                ], dim=0).sum(dim=0), p=2, dim=0)
            core.son_column.reset_for_new_stimulus(q_vec, initial_epistemic_drive=1.0)

            dynamic_state = core.export_language_dynamic_state(include_synapse_matrices=False)
            rows = []
            probability_vectors = []
            activity_vectors = []
            token_limit = min(len(target_ids), core.dendritic_plateau_readout.max_pos)
            for position in range(token_limit):
                core.load_language_dynamic_state(dynamic_state)
                prefix = target_ids[:position]
                token_ids, logits, mesh_out, _l5 = core._language_token_distribution(
                    q_vec, prefix, position)
                logits = logits.detach().float()
                probabilities = torch.softmax(logits, dim=0)
                target_id = int(target_ids[position])
                if target_id in token_ids:
                    target_index = token_ids.index(target_id)
                    target_rank = int((logits > logits[target_index]).sum().item()) + 1
                    target_probability = float(probabilities[target_index])
                else:
                    target_rank = None
                    target_probability = None
                top_indices = torch.topk(probabilities, k=min(5, probabilities.numel())).indices
                top5 = [{
                    "token": core.decode_token(int(token_ids[int(index)])),
                    "probability": float(probabilities[int(index)]),
                } for index in top_indices.tolist()]
                context = dict(getattr(core, "_last_mesh_context", {}))
                activity = getattr(mesh_out, "mesh_activity", None)
                if activity is None and getattr(mesh_out, "zone_event_frames", ()):
                    activity = getattr(mesh_out.zone_event_frames[-1], "mesh_activity", None)
                activity = (activity.detach().float().flatten().cpu().clone()
                            if isinstance(activity, torch.Tensor) else None)
                probability_vectors.append(probabilities.detach().cpu().clone())
                activity_vectors.append(activity)
                rows.append({
                    "position": position,
                    "prefix_length": len(prefix),
                    "gold_token": core.decode_token(target_id),
                    "gold_rank": target_rank,
                    "gold_probability": target_probability,
                    "top1": top5[0]["token"] if top5 else None,
                    "top5": top5,
                    "entropy_nats": float(-(probabilities *
                        probabilities.clamp_min(1e-12).log()).sum()),
                    "max_probability": float(probabilities.max()) if probabilities.numel() else 0.0,
                    "ca3_status": context.get("ca3_trace_status"),
                    "ca3_cue_available": bool(context.get("ca3_cue_available", False)),
                    "ca3_norm": float(context.get("ca3_norm", 0.0)),
                    "spike_count": float(mesh_out.spike_count_window.sum()),
                })
                dynamic_state = core.export_language_dynamic_state(
                    include_synapse_matrices=False)
            return {
                "enabled": bool(enabled),
                "positions_scored": len(rows),
                "gold_top1_hits": sum(row["gold_rank"] == 1 for row in rows),
                "gold_top5_hits": sum(row["gold_rank"] is not None and row["gold_rank"] <= 5
                                       for row in rows),
                "gold_rank_median": statistics.median(
                    [row["gold_rank"] for row in rows if row["gold_rank"] is not None]),
                "gold_rank_first": rows[0]["gold_rank"] if rows else None,
                "ca3_active_positions": sum(row["ca3_cue_available"] for row in rows),
                "rows": rows,
                "_probabilities": probability_vectors,
                "_activities": activity_vectors,
            }
    finally:
        core.apical_feedback_enabled = base_flag


def _paired_teacher_forced(on: dict[str, Any], off: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    rows = []
    for index, (left, right) in enumerate(zip(on["_probabilities"], off["_probabilities"])):
        delta = (left - right).abs()
        left_activity = on["_activities"][index]
        right_activity = off["_activities"][index]
        activity_cosine = None
        if (left_activity is not None and right_activity is not None
                and left_activity.shape == right_activity.shape):
            activity_cosine = float(torch.nn.functional.cosine_similarity(
                left_activity, right_activity, dim=0))
        rows.append({
            "position": index,
            "gold_rank_on": on["rows"][index]["gold_rank"],
            "gold_rank_off": off["rows"][index]["gold_rank"],
            "top1_on": on["rows"][index]["top1"],
            "top1_off": off["rows"][index]["top1"],
            "probability_tvd": float(0.5 * delta.sum()),
            "probability_max_abs_delta": float(delta.max()),
            "mesh_activity_cosine": activity_cosine,
        })
    return rows


def _free_run(assistant, prompt: str, enabled: bool, max_tokens: int) -> dict[str, Any]:
    import torch

    core = assistant.organism
    base_flag = bool(getattr(core, "apical_feedback_enabled", False))
    try:
        core.apical_feedback_enabled = bool(enabled)
        with assistant.evaluation_context():
            result = assistant.chat(prompt, max_tokens=max_tokens)
            evidence = result.get("token_evidence_trace", [])
            return {
                "enabled": bool(enabled),
                "text": str(result.get("pure_weight_generated_response", "")),
                "finish_reason": result.get("generation_finish_reason"),
                "generated_tokens": int(result.get("generated_tokens_count", 0)),
                "grounded_passive_diagnostic": result.get("grounded"),
                "steps": [{
                    "position": int(entry.get("position", -1)),
                    "winner": (core.decode_token(int(entry["winner"]))
                               if entry.get("winner") is not None else None),
                    "spike_count": float(entry.get("spike_count", 0.0)),
                    "context": dict(entry.get("context") or {}),
                } for entry in evidence],
            }
    finally:
        core.apical_feedback_enabled = base_flag


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "ca3_start_token_diagnostic_20261127.json")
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
        raise RuntimeError("Start-token probe must start without a checkpoint.")
    train_item, _ = _select_pairs(core)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_ca3_start_token_probe",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1,
        training_modules=["spiking", "dendritic", "hippocampus"])

    teacher_on = _teacher_forced(
        assistant, train_item["prompt"], train_item["response_ids"], True)
    teacher_off = _teacher_forced(
        assistant, train_item["prompt"], train_item["response_ids"], False)
    paired = _paired_teacher_forced(teacher_on, teacher_off)
    for trace in (teacher_on, teacher_off):
        trace.pop("_probabilities", None)
        trace.pop("_activities", None)
    free_on = _free_run(assistant, train_item["prompt"], True, args.max_tokens)
    free_off = _free_run(assistant, train_item["prompt"], False, args.max_tokens)
    report = {
        "schema": "ziwago.ca3_start_token_diagnostic.v1",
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
        "teacher_forced": {
            "ca3_on": teacher_on,
            "ca3_off": teacher_off,
            "paired_by_position": paired,
        },
        "free_run": {"ca3_on": free_on, "ca3_off": free_off},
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
        "teacher_forced": {
            "on_gold_top1_hits": teacher_on["gold_top1_hits"],
            "off_gold_top1_hits": teacher_off["gold_top1_hits"],
            "on_first_rank": teacher_on["gold_rank_first"],
            "off_first_rank": teacher_off["gold_rank_first"],
            "on_median_rank": teacher_on["gold_rank_median"],
            "off_median_rank": teacher_off["gold_rank_median"],
            "max_tvd": max((row["probability_tvd"] for row in paired), default=0.0),
        },
        "free_run": {
            "on": {key: free_on[key] for key in ("text", "finish_reason", "generated_tokens")},
            "off": {key: free_off[key] for key in ("text", "finish_reason", "generated_tokens")},
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
