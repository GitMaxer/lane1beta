#!/usr/bin/env python3
"""Paired ordinary-chat generation with the apical CA3 mesh cue on and off.

One Dolly pair trains the same fresh v20 organism as the CA3 cleanup probe.
Each A/B rollout runs in a restored evaluation context, so it starts from the
same learned weights and dynamic state. The probe reports actual output text
and the per-token mesh ledger; EOS and grounding are recorded, never gates.
Run under tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import json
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


def _mesh_trace(core, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for entry in evidence:
        context = dict(entry.get("context") or {})
        winner_id = entry.get("winner")
        rows.append({
            "position": int(entry.get("position", -1)),
            "winner": (core.decode_token(int(winner_id))
                       if winner_id is not None else None),
            "spike_count": float(entry.get("spike_count", 0.0)),
            "l5_norm": float(entry.get("l5_norm", 0.0)),
            "ca3_trace_status": context.get("ca3_trace_status"),
            "ca3_cue_available": bool(context.get("ca3_cue_available", False)),
            "ca3_norm": float(context.get("ca3_norm", 0.0)),
            "ca3_resonance": float(context.get("ca3_resonance", 0.0)),
            "ca3_match_resonance": float(context.get("ca3_match_resonance", 0.0)),
            "ca3_pole_idx": context.get("ca3_pole_idx"),
            "input_sources": int(context.get("input_sources", 0)),
            "episodic_candidates": int(context.get("episodic_candidates", 0)),
            "tdr_context_candidates": int(context.get("tdr_context_candidates", 0)),
        })
    active = [row for row in rows if row["ca3_cue_available"] and row["ca3_norm"] > 0.0]
    return {
        "mesh_steps": len(rows),
        "ca3_active_steps": len(active),
        "ca3_trace_statuses": sorted({str(row["ca3_trace_status"]) for row in rows}),
        "nonzero_spike_steps": sum(row["spike_count"] > 0.0 for row in rows),
        "rows": rows,
    }


def _run_chat(assistant, prompt: str, enabled: bool, max_tokens: int,
             reference_ids: list[int] | None = None) -> dict[str, Any]:
    import torch

    core = assistant.organism
    base_flag = bool(getattr(core, "apical_feedback_enabled", False))
    try:
        core.apical_feedback_enabled = bool(enabled)
        with assistant.evaluation_context():
            original = core._language_token_distribution
            distributions = []

            def capture_distribution(q_vec, prefix, pos, *args, **kwargs):
                output = original(q_vec, prefix, pos, *args, **kwargs)
                token_ids, logits, mesh_out, _l5 = output
                logits = logits.detach().float()
                probabilities = torch.softmax(logits, dim=0)
                top_indices = torch.topk(probabilities, k=min(5, probabilities.numel())).indices
                top_rows = [{
                    "token": core.decode_token(int(token_ids[int(index)])),
                    "probability": float(probabilities[int(index)]),
                    "logit": float(logits[int(index)]),
                } for index in top_indices.tolist()]
                target = (int(reference_ids[pos])
                          if reference_ids is not None and pos < len(reference_ids) else None)
                target_rank = None
                if target is not None and target in token_ids:
                    target_score = logits[token_ids.index(target)]
                    target_rank = int((logits > target_score).sum().item()) + 1
                activity = getattr(mesh_out, "mesh_activity", None)
                if activity is None and getattr(mesh_out, "zone_event_frames", ()):
                    activity = getattr(mesh_out.zone_event_frames[-1], "mesh_activity", None)
                activity = (activity.detach().float().flatten().cpu().clone()
                            if isinstance(activity, torch.Tensor) else None)
                distributions.append({
                    "position": int(pos),
                    "prefix_length": len(prefix),
                    "top5": top_rows,
                    "max_probability": float(probabilities.max()) if probabilities.numel() else 0.0,
                    "entropy_nats": float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()),
                    "reference_token": core.decode_token(target) if target is not None else None,
                    "reference_token_rank": target_rank,
                    "_probabilities": probabilities.detach().cpu().clone(),
                    "_mesh_activity": activity,
                })
                return output

            had_instance_method = "_language_token_distribution" in vars(core)
            previous_instance_method = vars(core).get("_language_token_distribution")
            core._language_token_distribution = capture_distribution
            try:
                result = assistant.chat(prompt, max_tokens=max_tokens)
                evidence = list(result.get("token_evidence_trace", []))
                return {
                    "ca3_apical_enabled": bool(enabled),
                    "text": str(result.get("pure_weight_generated_response", "")),
                    "route": result.get("generation_route"),
                    "main_beam_entered": bool(result.get("main_beam_entered", False)),
                    "main_beam_tokens": int(result.get("main_beam_tokens", 0)),
                    "generated_tokens_count": int(result.get("generated_tokens_count", 0)),
                    "finish_reason": result.get("generation_finish_reason"),
                    "stopped_by_eos": bool(result.get("stopped_naturally_by_son_eos", False)
                                            or result.get("stopped_by_learned_eos", False)),
                    "ca3_top1_resonance": float(result.get("ca3_top1_resonance", 0.0)),
                    "grounded_passive_diagnostic": result.get("grounded"),
                    "generation_gate_bypassed": result.get("generation_gate_bypassed"),
                    "mesh": _mesh_trace(core, evidence),
                    "token_distribution_trace": [
                        {key: value for key, value in row.items() if not key.startswith("_")}
                        for row in distributions
                    ],
                    "_distribution_tensors": distributions,
                }
            finally:
                if had_instance_method:
                    core._language_token_distribution = previous_instance_method
                else:
                    delattr(core, "_language_token_distribution")
    finally:
        core.apical_feedback_enabled = base_flag


def _compare_distribution_traces(on: dict[str, Any], off: dict[str, Any]) -> list[dict[str, Any]]:
    import torch

    rows = []
    on_trace = on.pop("_distribution_tensors", [])
    off_trace = off.pop("_distribution_tensors", [])
    for left, right in zip(on_trace, off_trace):
        left_probs = left["_probabilities"]
        right_probs = right["_probabilities"]
        row = {
            "position_on": left["position"],
            "position_off": right["position"],
            "prefix_length_on": left["prefix_length"],
            "prefix_length_off": right["prefix_length"],
            "top1_on": left["top5"][0]["token"] if left["top5"] else None,
            "top1_off": right["top5"][0]["token"] if right["top5"] else None,
            "reference_rank_on": left["reference_token_rank"],
            "reference_rank_off": right["reference_token_rank"],
            "max_probability_on": left["max_probability"],
            "max_probability_off": right["max_probability"],
        }
        if left_probs.shape == right_probs.shape:
            delta = (left_probs - right_probs).abs()
            row["probability_total_variation"] = float(0.5 * delta.sum())
            row["probability_max_abs_delta"] = float(delta.max())
        else:
            row["probability_total_variation"] = None
            row["probability_max_abs_delta"] = None
        left_activity = left.get("_mesh_activity")
        right_activity = right.get("_mesh_activity")
        if (left_activity is not None and right_activity is not None
                and left_activity.shape == right_activity.shape):
            row["mesh_activity_cosine"] = float(torch.nn.functional.cosine_similarity(
                left_activity, right_activity, dim=0))
            row["mesh_activity_l2_delta"] = float((left_activity - right_activity).norm())
        else:
            row["mesh_activity_cosine"] = None
            row["mesh_activity_l2_delta"] = None
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "ca3_free_run_ablation_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=16)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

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
        raise RuntimeError("CA3 free-run probe must start without a checkpoint.")

    train_item, _ = _select_pairs(core)
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair(
        source_dataset="dolly15k_ca3_free_run_probe",
        stimulus_ids=list(train_item["prompt_ids"]),
        response_ids=list(train_item["response_ids"]),
        quality_reward_hint=1.0, split="train")
    training = core.train_wave_with_neuromodulator_reward(
        [pair], wave_idx=1,
        training_modules=["spiking", "dendritic", "hippocampus"])
    if not bool(getattr(core, "apical_feedback_enabled", False)):
        raise RuntimeError("Fresh v20 must wire CA3 apical feedback by default.")

    cases = [
        ("train_exact", train_item["prompt"]),
        ("paraphrase", "How do camels survive for long periods without water?"),
        ("related_but_different", "What helps camels find water in a desert?"),
        ("unrelated_control", "What is the capital city of France?"),
    ]
    comparisons = {}
    for name, prompt in cases:
        targets = train_item["response_ids"] if name == "train_exact" else None
        on = _run_chat(assistant, prompt, True, args.max_tokens, targets)
        off = _run_chat(assistant, prompt, False, args.max_tokens, targets)
        distribution_comparison = _compare_distribution_traces(on, off)
        comparisons[name] = {
            "prompt": prompt,
            "ca3_on": on,
            "ca3_off": off,
            "text_changed": on["text"] != off["text"],
            "mesh_winner_sequence_changed": [row["winner"] for row in on["mesh"]["rows"]]
            != [row["winner"] for row in off["mesh"]["rows"]],
            "distribution_comparison": distribution_comparison,
        }

    report = {
        "schema": "ziwago.ca3_free_run_ablation_probe.v1",
        "purpose": "ordinary chat free-run; apical CA3 cue on/off; no EOS/grounding acceptance",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "max_tokens": int(args.max_tokens),
        "train_pair": {
            "line_1based": train_item["line"],
            "sha256": train_item["sha256"],
            "prompt": train_item["prompt"],
            "reference_response": train_item["response"],
            "response_tokens": len(train_item["response_ids"]),
        },
        "training": {key: value for key, value in training.items()
                     if key != "organism"},
        "apical_feedback_default": bool(core.apical_feedback_enabled),
        "conditions": comparisons,
        "summary": {
            "cases_with_any_ca3_cue_on": sum(
                item["ca3_on"]["mesh"]["ca3_active_steps"] > 0
                for item in comparisons.values()),
            "cases_with_changed_text": sum(item["text_changed"] for item in comparisons.values()),
            "cases_with_changed_mesh_winners": sum(
                item["mesh_winner_sequence_changed"] for item in comparisons.values()),
            "cases_with_distribution_change": sum(
                any((row["probability_total_variation"] or 0.0) > 1e-8
                    for row in item["distribution_comparison"])
                for item in comparisons.values()),
            "max_probability_total_variation": max((
                row["probability_total_variation"] or 0.0
                for item in comparisons.values()
                for row in item["distribution_comparison"]), default=0.0),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training": {key: report["training"].get(key) for key in (
            "training_modules", "tokens_trained", "dendritic_pairs_trained",
            "hippocampal_episodes_trained", "episode_trace_registrations")},
        "summary": report["summary"],
        "cases": {name: {
            "on_text": row["ca3_on"]["text"],
            "off_text": row["ca3_off"]["text"],
            "on_cue_steps": row["ca3_on"]["mesh"]["ca3_active_steps"],
            "off_cue_steps": row["ca3_off"]["mesh"]["ca3_active_steps"],
            "text_changed": row["text_changed"],
            "distribution_tvd": [pair["probability_total_variation"]
                                 for pair in row["distribution_comparison"]],
            "reference_rank_on": [step["reference_token_rank"]
                                  for step in row["ca3_on"]["token_distribution_trace"]],
            "reference_rank_off": [step["reference_token_rank"]
                                   for step in row["ca3_off"]["token_distribution_trace"]],
        } for name, row in comparisons.items()},
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
