#!/usr/bin/env python3
"""Compare surface repetition with paraphrase diversity on a held-out query.

Each arm starts from the same fresh v20 seed. One arm trains the same camel
fact three times with one surface form; the other trains three existing
paraphrases of that fact. For each arm, an ordinary chat start state is
captured and the same gold answer is replayed from that exact state. The probe
reports token ranks plus mesh/spiking feature separation at response positions.
Run through tools/limited_run.py.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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

from mesh_contextual_v2_p3_three_arm_training import TRAIN_EXAMPLES  # noqa: E402

EVAL_PROMPTS = [
    {"id": "familiar_surface", "prompt": TRAIN_EXAMPLES[0]["prompt"]},
    {"id": "heldout_formulation", "prompt": "Why do camels last so long during dry periods?"},
]
EVAL_RESPONSE = TRAIN_EXAMPLES[0]["response"]


def _feature_snapshot(core) -> tuple[Any, Any]:
    import torch

    feature = getattr(core.spiking_language_loop, "last_features", None)
    mesh = getattr(core.moe_cortex.synaptic_mesh, "population_state", None)
    feature = (feature.detach().float().reshape(-1).cpu().clone()
               if isinstance(feature, torch.Tensor) else torch.zeros(0))
    mesh = (mesh.detach().float().reshape(-1).cpu().clone()
            if isinstance(mesh, torch.Tensor) else torch.zeros(0))
    return feature, mesh


def _cosine(a, b) -> float | None:
    import torch
    import torch.nn.functional as F

    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return None
    if a.numel() == 0 or a.shape != b.shape:
        return None
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), dim=1,
                                     eps=1e-12)[0])


def _anchors(core, response_ids: list[int], eos_id: int) -> dict[str, int]:
    punctuation = next((i for i, token_id in enumerate(response_ids)
                        if core.decode_token(int(token_id)).strip() in {".", "!", "?"}),
                       len(response_ids) - 1)
    middle = max(0, min(punctuation - 1, len(response_ids) // 2))
    return {
        "start": 0,
        "middle_content": middle,
        "pre_punctuation": max(0, punctuation - 1),
        "punctuation": punctuation,
        "eos": len(response_ids),
    }


def _measure_case(assistant, prompt: str, response_ids: list[int], *, max_tokens: int) -> dict[str, Any]:
    import torch

    core = assistant.organism
    targets = [*response_ids, int(core.eos_token_id)]
    captured: dict[str, Any] = {"query": None, "initial_state": None,
                                "first_free_logits": None, "first_free_ids": None}
    with assistant.evaluation_context():
        original = core._language_token_distribution

        def capture_first(q_vec, prefix, position, *args, **kwargs):
            if captured["initial_state"] is None:
                captured["query"] = q_vec.detach().clone()
                captured["initial_state"] = core.export_language_dynamic_state(
                    include_synapse_matrices=False)
            output = original(q_vec, prefix, position, *args, **kwargs)
            if captured["first_free_logits"] is None:
                captured["first_free_ids"] = list(output[0])
                captured["first_free_logits"] = output[1].detach().float().cpu().clone()
            return output

        had_instance = "_language_token_distribution" in vars(core)
        old_instance = vars(core).get("_language_token_distribution")
        core._language_token_distribution = capture_first
        try:
            chat = assistant.chat(prompt, max_tokens=max_tokens)
        finally:
            if had_instance:
                core._language_token_distribution = old_instance
            else:
                delattr(core, "_language_token_distribution")

        if captured["initial_state"] is None:
            raise RuntimeError("Ordinary chat did not reach the mesh decoder.")

        free_logits = captured["first_free_logits"]
        free_probs = torch.softmax(free_logits, dim=0)
        teacher_rows = []
        feature_states = []
        mesh_states = []
        dynamic_state = captured["initial_state"]
        for position, target_id in enumerate(targets):
            if position >= core.dendritic_plateau_readout.max_pos:
                break
            core.load_language_dynamic_state(dynamic_state)
            token_ids, logits, mesh_out, _ = original(
                captured["query"], targets[:position], position)
            logits = logits.detach().float()
            if int(target_id) not in token_ids:
                raise RuntimeError(f"Gold token absent from mesh vocabulary at {position}.")
            target_index = token_ids.index(int(target_id))
            target_logit = logits[target_index]
            rank = int((logits > target_logit).sum().item()) + 1
            probabilities = torch.softmax(logits, dim=0)
            feature, mesh_state = _feature_snapshot(core)
            feature_states.append(feature)
            mesh_states.append(mesh_state)
            token_surface = core.decode_token(int(target_id))
            teacher_rows.append({
                "position": position,
                "phase": ("eos" if int(target_id) == int(core.eos_token_id) else
                          "punctuation" if token_surface.strip() in {".", "!", "?"} else
                          "start_content" if position == 0 else "content"),
                "gold_token": token_surface,
                "gold_rank": rank,
                "gold_probability": float(probabilities[target_index]),
                "top1": core.decode_token(int(token_ids[int(logits.argmax())])),
                "entropy_nats": float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()),
                "max_probability": float(probabilities.max()),
                "spiking_feature_norm": float(feature.norm()),
                "mesh_population_state_norm": float(mesh_state.norm()),
                "spike_count": float(mesh_out.spike_count_window.sum()),
            })
            dynamic_state = core.export_language_dynamic_state(
                include_synapse_matrices=False)

        anchors = _anchors(core, response_ids, int(core.eos_token_id))
        anchor_positions = {name: pos for name, pos in anchors.items()
                            if pos < len(teacher_rows)}
        pairwise = {}
        for left_name, left_pos in anchor_positions.items():
            for right_name, right_pos in anchor_positions.items():
                if right_pos <= left_pos:
                    continue
                key = f"{left_name}_to_{right_name}"
                pairwise[key] = {
                    "positions": [left_pos, right_pos],
                    "spiking_feature_cosine": _cosine(
                        feature_states[left_pos], feature_states[right_pos]),
                    "mesh_state_cosine": _cosine(
                        mesh_states[left_pos], mesh_states[right_pos]),
                }

        first_target_id = int(targets[0])
        free_target_rank = None
        if first_target_id in captured["first_free_ids"]:
            free_index = captured["first_free_ids"].index(first_target_id)
            free_target_rank = int((free_logits > free_logits[free_index]).sum().item()) + 1
        free_tvd = None
        if teacher_rows and len(free_probs) == len(torch.softmax(
                torch.zeros_like(free_logits), dim=0)):
            # Position-zero teacher probabilities are recomputed in the same
            # vocabulary and from the exact captured start state.
            core.load_language_dynamic_state(captured["initial_state"])
            first_ids, first_logits, _, _ = original(captured["query"], [], 0)
            teacher_probs = torch.softmax(first_logits.detach().float().cpu(), dim=0)
            if list(first_ids) == captured["first_free_ids"]:
                free_tvd = float(0.5 * (free_probs - teacher_probs).abs().sum())

        ranks = [row["gold_rank"] for row in teacher_rows]
        punctuation_position = anchors["punctuation"]
        start_mid_end = {
            "start": teacher_rows[0],
            "middle_content": teacher_rows[min(anchors["middle_content"], len(teacher_rows) - 1)],
            "pre_punctuation": teacher_rows[min(anchors["pre_punctuation"], len(teacher_rows) - 1)],
            "punctuation": teacher_rows[min(punctuation_position, len(teacher_rows) - 1)],
            "eos": teacher_rows[-1],
        }
        return {
            "prompt": prompt,
            "reference_response": core.decode_tokens(response_ids),
            "free_run": {
                "text": str(chat.get("pure_weight_generated_response", "")),
                "finish_reason": chat.get("generation_finish_reason"),
                "generated_tokens": int(chat.get("generated_tokens_count", 0)),
                "first_gold_rank": free_target_rank,
                "first_gold_probability_tvd_vs_teacher_forced": free_tvd,
                "token_winners": [
                    core.decode_token(int(row["winner"]))
                    for row in chat.get("token_evidence_trace", [])
                    if isinstance(row, dict) and row.get("winner") is not None
                ],
            },
            "teacher_forced": {
                "positions_scored": len(teacher_rows),
                "gold_top1_hits": sum(row["gold_rank"] == 1 for row in teacher_rows),
                "gold_top5_hits": sum(row["gold_rank"] <= 5 for row in teacher_rows),
                "gold_rank_median": statistics.median(ranks) if ranks else None,
                "mean_entropy_nats": statistics.mean(
                    row["entropy_nats"] for row in teacher_rows) if teacher_rows else None,
                "position_anchors": start_mid_end,
                "position_pairwise_similarity": pairwise,
                "rows": teacher_rows,
            },
        }


def _make_arm_pairs(core, arm: str):
    from ziwago.app.data import TokenizedDialogPair

    examples = ([TRAIN_EXAMPLES[0]] * 3 if arm == "surface_repetition" else TRAIN_EXAMPLES)
    pairs = []
    # Initialize the same readout address columns before baseline scoring in
    # both arms. Otherwise the different labels themselves change the fresh
    # readout layout and contaminate the before/after comparison.
    target_ids = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    }
    example_rows = []
    for index, item in enumerate(examples):
        prompt_ids = list(core.encode_text(item["prompt"]))
        response_ids = list(core.encode_text(item["response"]))
        if (not prompt_ids or len(response_ids) < 2
                or len(response_ids) >= core.dendritic_plateau_readout.max_pos):
            raise RuntimeError(f"Invalid training item {item['prompt']!r}")
        target_ids.update(response_ids)
        pairs.append(TokenizedDialogPair(
            source_dataset=f"mesh_positional_variation_{arm}",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
        example_rows.append({
            "presentation": index + 1,
            "prompt": item["prompt"],
            "response": item["response"],
            "prompt_tokens": len(prompt_ids),
            "response_tokens": len(response_ids),
            "sha256": hashlib.sha256(
                (item["prompt"] + "\n" + item["response"]).encode("utf-8")).hexdigest(),
        })
    for token_id in sorted(target_ids | {int(core.eos_token_id)}):
        core.dendritic_plateau_readout._ensure_token_col(int(token_id))
    return pairs, example_rows, len(target_ids | {int(core.eos_token_id)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_positional_variation_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()

    import torch
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    arms = {}
    for arm_name in ("surface_repetition", "paraphrase_variation"):
        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
            seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
        core = assistant.organism
        if assistant.loaded_checkpoint_info:
            raise RuntimeError(f"{arm_name}: expected fresh no-checkpoint organism")
        core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
        pairs, training_examples, equalized_target_columns = _make_arm_pairs(core, arm_name)
        eval_ids = list(core.encode_text(EVAL_RESPONSE))

        before = {
            query["id"]: _measure_case(
                assistant, query["prompt"], eval_ids, max_tokens=args.max_tokens)
            for query in EVAL_PROMPTS
        }
        training = core.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=1,
            training_modules=["spiking", "dendritic", "hippocampus"])
        after = {
            query["id"]: _measure_case(
                assistant, query["prompt"], eval_ids, max_tokens=args.max_tokens)
            for query in EVAL_PROMPTS
        }
        training_summary = {key: training.get(key) for key in (
            "training_modules", "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_time_resolved_credit_tokens",
            "synaptic_mesh_time_resolved_credit_ticks", "synaptic_mesh_update_norm_sum",
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "elapsed_sec", "throughput_tok_per_sec")
            if key in training}
        arms[arm_name] = {
            "training_examples": training_examples,
            "equalized_readout_target_columns": equalized_target_columns,
            "training_input_tokens": sum(row["prompt_tokens"] for row in training_examples),
            "training_target_tokens": sum(row["response_tokens"] for row in training_examples),
            "training": training_summary,
            "before_training": before,
            "after_training": after,
        }
        del assistant, core, pairs
        gc.collect()

    report = {
        "schema": "ziwago.mesh_positional_variation_probe.v1",
        "purpose": "same-seed comparison of three repeated surface examples versus three paraphrases; diagnostics only",
        "checkpoint_loaded": False,
        "seed_per_arm": int(args.seed),
        "training_modules": ["spiking", "dendritic", "hippocampus"],
        "training_fact": "camel water conservation and hump-fat energy reserve",
        "training_examples_per_arm": 3,
        "readout_target_columns_equalized_across_arms": True,
        "evaluation_response": EVAL_RESPONSE,
        "evaluation_prompts": EVAL_PROMPTS,
        "max_tokens": int(args.max_tokens),
        "arms": arms,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "arms": {
            name: {
                "input_tokens": arm["training_input_tokens"],
                "target_tokens": arm["training_target_tokens"],
                "training": arm["training"],
                "after": {
                    key: {
                        "free_text": value["free_run"]["text"],
                        "finish_reason": value["free_run"]["finish_reason"],
                        "first_rank": value["teacher_forced"]["position_anchors"]["start"]["gold_rank"],
                        "middle_rank": value["teacher_forced"]["position_anchors"]["middle_content"]["gold_rank"],
                        "punct_rank": value["teacher_forced"]["position_anchors"]["punctuation"]["gold_rank"],
                        "eos_rank": value["teacher_forced"]["position_anchors"]["eos"]["gold_rank"],
                        "gold_top1_hits": value["teacher_forced"]["gold_top1_hits"],
                        "feature_cos_start_to_eos": value["teacher_forced"]["position_pairwise_similarity"].get("start_to_eos", {}).get("spiking_feature_cosine"),
                        "mesh_cos_start_to_eos": value["teacher_forced"]["position_pairwise_similarity"].get("start_to_eos", {}).get("mesh_state_cosine"),
                    } for key, value in arm["after_training"].items()
                },
            } for name, arm in arms.items()
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
