#!/usr/bin/env python3
"""Test whether mesh features align to semantic phases across gold paraphrases.

Train the existing three-example camel microset once. For the same ordinary
chat prompt and captured initial state, teacher-force three held-out answers
with matched semantic order: energy from hump fat, then water conservation.
Compare within-phase similarity across phrasings with energy-vs-water
similarity. This is a diagnostic of representation geometry, not an acceptance
test or a quality benchmark. Run through tools/limited_run.py.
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

from mesh_contextual_v2_p3_three_arm_training import TRAIN_EXAMPLES  # noqa: E402

PROMPT = TRAIN_EXAMPLES[0]["prompt"]
GOLD_ANSWERS = [
    "Camels carry fat in their humps as an energy reserve. Their bodies conserve water efficiently.",
    "Hump fat gives camels energy during dry periods. They also lose very little water.",
    "Fat stored in a camel's hump supplies energy. Its body limits water loss.",
]


def _clone_vector(value):
    import torch

    return (value.detach().float().reshape(-1).cpu().clone()
            if isinstance(value, torch.Tensor) else torch.zeros(0))


def _cosine(left, right) -> float | None:
    import torch
    import torch.nn.functional as F

    if (not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor)
            or left.numel() == 0 or left.shape != right.shape):
        return None
    return float(F.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0),
                                     dim=1, eps=1e-12)[0])


def _phase_layout(core, response_ids: list[int]) -> dict[str, Any]:
    punctuation_positions = []
    for pos, token_id in enumerate(response_ids):
        surface = core.decode_token(int(token_id)).strip()
        if surface.endswith((".", "!", "?")):
            punctuation_positions.append(pos)
    if len(punctuation_positions) != 2:
        raise RuntimeError(
            f"Expected two sentence-final punctuation positions, got {punctuation_positions}; "
            f"decoded={core.decode_tokens(response_ids)!r}")
    first_boundary, final_boundary = punctuation_positions
    energy_positions = list(range(0, first_boundary))
    water_positions = list(range(first_boundary + 1, final_boundary))
    if not energy_positions or not water_positions:
        raise RuntimeError("Could not identify non-empty energy and water clauses.")
    return {
        "start": [0],
        "energy_clause": energy_positions,
        "inter_clause_boundary": [first_boundary],
        "water_clause": water_positions,
        "final_boundary": [final_boundary],
        "eos": [len(response_ids)],
        "sentence_final_punctuation_positions": punctuation_positions,
    }


def _capture_chat_start(assistant, *, max_tokens: int, prompt: str = PROMPT) -> dict[str, Any]:
    core = assistant.organism
    captured: dict[str, Any] = {"query": None, "state": None,
                                "first_ids": None, "first_logits": None}
    with assistant.evaluation_context():
        original = core._language_token_distribution

        def capture(q_vec, prefix, position, *args, **kwargs):
            if captured["state"] is None:
                captured["query"] = q_vec.detach().clone()
                captured["state"] = core.export_language_dynamic_state(
                    include_synapse_matrices=False)
            output = original(q_vec, prefix, position, *args, **kwargs)
            if captured["first_logits"] is None:
                captured["first_ids"] = list(output[0])
                captured["first_logits"] = output[1].detach().float().cpu().clone()
            return output

        had_instance = "_language_token_distribution" in vars(core)
        prior_instance = vars(core).get("_language_token_distribution")
        core._language_token_distribution = capture
        try:
            chat = assistant.chat(prompt, max_tokens=max_tokens)
        finally:
            if had_instance:
                core._language_token_distribution = prior_instance
            else:
                delattr(core, "_language_token_distribution")
    if captured["state"] is None:
        raise RuntimeError("Ordinary chat did not reach the mesh decoder.")
    return {
        "query": captured["query"],
        "state": captured["state"],
        "first_ids": captured["first_ids"],
        "first_logits": captured["first_logits"],
        "free_run": {
            "prompt": prompt,
            "text": str(chat.get("pure_weight_generated_response", "")),
            "finish_reason": chat.get("generation_finish_reason"),
            "generated_tokens": int(chat.get("generated_tokens_count", 0)),
            "token_winners": [
                core.decode_token(int(row["winner"]))
                for row in chat.get("token_evidence_trace", [])
                if isinstance(row, dict) and row.get("winner") is not None
            ],
        },
    }


def _trace_answers(assistant, start: dict[str, Any]) -> dict[str, Any]:
    import torch

    core = assistant.organism
    original = core._language_token_distribution
    responses: dict[str, Any] = {}
    feature_by_phase: dict[str, list[Any]] = {}
    mesh_by_phase: dict[str, list[Any]] = {}

    with assistant.evaluation_context():
        for answer_index, answer in enumerate(GOLD_ANSWERS):
            response_ids = list(core.encode_text(answer))
            if not response_ids or len(response_ids) + 1 > core.dendritic_plateau_readout.max_pos:
                raise RuntimeError(f"Gold response exceeds positional limit: {answer!r}")
            targets = [*response_ids, int(core.eos_token_id)]
            phases = _phase_layout(core, response_ids)
            rows = []
            features = []
            mesh_states = []
            dynamic_state = start["state"]

            for position, target_id in enumerate(targets):
                core.load_language_dynamic_state(dynamic_state)
                token_ids, logits, mesh_out, _l5 = original(
                    start["query"], targets[:position], position)
                logits = logits.detach().float()
                if int(target_id) not in token_ids:
                    raise RuntimeError(
                        f"Gold target absent from mesh output at answer {answer_index + 1}, "
                        f"position {position}: {core.decode_token(int(target_id))!r}")
                target_index = token_ids.index(int(target_id))
                probabilities = torch.softmax(logits, dim=0)
                feature = _clone_vector(core.spiking_language_loop.last_features)
                mesh_state = _clone_vector(core.moe_cortex.synaptic_mesh.population_state)
                features.append(feature)
                mesh_states.append(mesh_state)
                surface = core.decode_token(int(target_id))
                if int(target_id) == int(core.eos_token_id):
                    phase = "eos"
                elif position == phases["sentence_final_punctuation_positions"][0]:
                    phase = "inter_clause_boundary"
                elif position == phases["sentence_final_punctuation_positions"][1]:
                    phase = "final_boundary"
                elif position in phases["energy_clause"]:
                    phase = "energy_clause"
                else:
                    phase = "water_clause"
                rows.append({
                    "position": position,
                    "phase": phase,
                    "target": surface,
                    "gold_rank": int((logits > logits[target_index]).sum().item()) + 1,
                    "gold_probability": float(probabilities[target_index]),
                    "top1": core.decode_token(int(token_ids[int(logits.argmax())])),
                    "target_logit": float(logits[target_index]),
                    "top1_logit": float(logits.max()),
                    "target_minus_top1_logit": float(logits[target_index] - logits.max()),
                    "entropy_nats": float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum()),
                    "spiking_feature_norm": float(feature.norm()),
                    "mesh_state_norm": float(mesh_state.norm()),
                    "spike_count": float(mesh_out.spike_count_window.sum()),
                })
                dynamic_state = core.export_language_dynamic_state(
                    include_synapse_matrices=False)

            phase_vectors = {"spiking_feature": {}, "mesh_state": {}}
            for modality, vectors in (("spiking_feature", features),
                                      ("mesh_state", mesh_states)):
                for phase_name in ("start", "energy_clause", "inter_clause_boundary",
                                   "water_clause", "final_boundary", "eos"):
                    positions = phases[phase_name]
                    selected = [vectors[index] for index in positions if index < len(vectors)]
                    if selected and selected[0].numel() > 0:
                        phase_vectors[modality][phase_name] = torch.stack(selected).mean(dim=0)
                    else:
                        phase_vectors[modality][phase_name] = torch.zeros(0)
            feature_by_phase[answer_index] = phase_vectors["spiking_feature"]
            mesh_by_phase[answer_index] = phase_vectors["mesh_state"]

            free_rank = None
            first_target = int(targets[0])
            if first_target in start["first_ids"]:
                free_idx = start["first_ids"].index(first_target)
                free_logits = start["first_logits"]
                free_rank = int((free_logits > free_logits[free_idx]).sum().item()) + 1
            responses[f"answer_{answer_index + 1}"] = {
                "reference": answer,
                "token_count_including_eos": len(targets),
                "phase_positions": phases,
                "free_run_first_gold_rank": free_rank,
                "teacher_forced": {
                    "positions_scored": len(rows),
                    "gold_top1_hits": sum(row["gold_rank"] == 1 for row in rows),
                    "gold_top5_hits": sum(row["gold_rank"] <= 5 for row in rows),
                    "gold_rank_median": statistics.median(row["gold_rank"] for row in rows),
                    "mean_entropy_nats": statistics.mean(row["entropy_nats"] for row in rows),
                    "phase_rank_medians": {
                        name: statistics.median(row["gold_rank"] for row in rows
                                                if row["phase"] == name)
                        for name in ("energy_clause", "inter_clause_boundary",
                                     "water_clause", "final_boundary", "eos")
                        if any(row["phase"] == name for row in rows)
                    },
                    "rows": rows,
                },
            }

    similarity = {}
    for modality, phase_map in (("spiking_feature", feature_by_phase),
                                ("mesh_state", mesh_by_phase)):
        phase_names = ("start", "energy_clause", "inter_clause_boundary",
                       "water_clause", "final_boundary", "eos")
        same_phase = {}
        for phase in phase_names:
            values = []
            for i in range(len(GOLD_ANSWERS)):
                for j in range(i + 1, len(GOLD_ANSWERS)):
                    value = _cosine(phase_map[i][phase], phase_map[j][phase])
                    if value is not None:
                        values.append(value)
            same_phase[phase] = values
        energy_water = []
        for i in range(len(GOLD_ANSWERS)):
            for j in range(len(GOLD_ANSWERS)):
                value = _cosine(phase_map[i]["energy_clause"],
                                phase_map[j]["water_clause"])
                if value is not None:
                    energy_water.append(value)
        content_same = [value for name in ("energy_clause", "water_clause")
                        for value in same_phase[name]]
        similarity[modality] = {
            "same_phase_cross_answer_mean_cosine": (
                statistics.mean(content_same) if content_same else None),
            "energy_vs_water_cross_answer_mean_cosine": (
                statistics.mean(energy_water) if energy_water else None),
            "same_minus_cross_phase_cosine_margin": (
                statistics.mean(content_same) - statistics.mean(energy_water)
                if content_same and energy_water else None),
            "same_phase_cosines_by_phase": same_phase,
            "energy_vs_water_cosines": energy_water,
        }
    return {"answers": responses, "semantic_phase_alignment": similarity}


def _train_with_credit_attribution(core, pairs):
    """Observe the exact local mesh distribution and update returned per target."""
    import torch

    loop = core.spiking_language_loop
    component_original = core._language_token_components
    learn_original = loop.learn
    target_phases = []
    for pair in pairs:
        phases = []
        for token_id in pair.response_ids:
            surface = core.decode_token(int(token_id)).strip()
            phases.append("punctuation" if surface.endswith((".", "!", "?")) else "content")
        phases.append("eos")
        target_phases.append(phases)
    state: dict[str, Any] = {"pair_index": -1, "position": None, "mesh_logits": None,
                             "cortical_out": None}
    records = []

    def component_observer(*args, **kwargs):
        position = int(kwargs.get("pos", args[2] if len(args) > 2 else -1))
        if position == 0:
            state["pair_index"] += 1
        output = component_original(*args, **kwargs)
        components, cortical_out = output[0], output[1]
        state["position"] = position
        state["mesh_logits"] = components.get("spiking")
        state["cortical_out"] = cortical_out
        return output

    def learn_observer(cortical_out, target_token, *args, **kwargs):
        pair_index = int(state["pair_index"])
        position = int(state["position"] if state["position"] is not None else -1)
        phase = (target_phases[pair_index][position]
                 if 0 <= pair_index < len(target_phases)
                 and 0 <= position < len(target_phases[pair_index]) else "unmatched")
        logits = state["mesh_logits"]
        token_ids = list(loop.token_ids)
        pre = {}
        if isinstance(logits, torch.Tensor) and logits.numel() and int(target_token) in loop.token_to_col:
            logits = logits.detach().float()
            target_col = int(loop.token_to_col[int(target_token)])
            if target_col < logits.numel():
                target_score = logits[target_col]
                probs = torch.softmax(logits, dim=0)
                pre = {
                    "target_rank": int((logits > target_score).sum().item()) + 1,
                    "target_probability": float(probs[target_col]),
                    "target_nll": float(-torch.log_softmax(logits, dim=0)[target_col]),
                    "target_logit": float(target_score),
                    "top1_token": int(token_ids[int(logits.argmax())]),
                    "top1_logit": float(logits.max()),
                }
        update = learn_original(cortical_out, target_token, *args, **kwargs)
        out = cortical_out
        records.append({
            "pair_index": pair_index,
            "position": position,
            "phase": phase,
            "target_token": int(target_token),
            "target_surface": core.decode_token(int(target_token)),
            **pre,
            "spike_count": float(out.spike_count_window.sum()),
            "feature_norm": update.get("feature_norm"),
            "loss": update.get("loss"),
            "apical_error_norm": update.get("apical_error_norm"),
            "readout_update_norm": update.get("readout_update_norm"),
            "temporal_encoder_update_norm": update.get("temporal_encoder_update_norm"),
            "mesh_update_norm": update.get("mesh_update_norm"),
            "updated": bool(update.get("updated", False)),
        })
        return update

    core._language_token_components = component_observer
    loop.learn = learn_observer
    try:
        training = core.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=1, training_modules=["spiking", "dendritic", "hippocampus"])
    finally:
        core._language_token_components = component_original
        loop.learn = learn_original

    by_phase = {}
    for phase in ("content", "punctuation", "eos", "unmatched"):
        rows = [row for row in records if row["phase"] == phase]
        by_phase[phase] = {
            "events": len(rows),
            "updated_events": sum(row["updated"] for row in rows),
            "mean_target_nll_before_update": (
                statistics.mean(row["target_nll"] for row in rows
                                if row.get("target_nll") is not None)
                if any(row.get("target_nll") is not None for row in rows) else None),
            "median_target_rank_before_update": (
                statistics.median(row["target_rank"] for row in rows
                                  if row.get("target_rank") is not None)
                if any(row.get("target_rank") is not None for row in rows) else None),
            "target_top1_hits_before_update": sum(row.get("target_rank") == 1 for row in rows),
            "mean_spike_count": statistics.mean(row["spike_count"] for row in rows) if rows else None,
            "sum_readout_update_norm": sum(float(row.get("readout_update_norm") or 0.0)
                                            for row in rows),
            "sum_temporal_encoder_update_norm": sum(
                float(row.get("temporal_encoder_update_norm") or 0.0) for row in rows),
            "sum_mesh_update_norm": sum(float(row.get("mesh_update_norm") or 0.0)
                                         for row in rows),
            "mean_apical_error_norm": (
                statistics.mean(float(row["apical_error_norm"]) for row in rows
                                if row.get("apical_error_norm") is not None)
                if any(row.get("apical_error_norm") is not None for row in rows) else None),
        }
    return training, {"by_target_class": by_phase, "events": records}


def _target_score_deltas(baseline: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    phase_rows: dict[str, list[dict[str, Any]]] = {}
    for answer_key, before in baseline["answers"].items():
        after = trained["answers"][answer_key]
        for left, right in zip(before["teacher_forced"]["rows"],
                               after["teacher_forced"]["rows"]):
            if left["target"] != right["target"] or left["phase"] != right["phase"]:
                raise RuntimeError("Teacher-forced target alignment changed across training.")
            phase_rows.setdefault(left["phase"], []).append({
                "answer": answer_key,
                "position": int(left["position"]),
                "target": left["target"],
                "target_logit_delta": right["target_logit"] - left["target_logit"],
                "target_minus_top1_delta": (
                    right["target_minus_top1_logit"] - left["target_minus_top1_logit"]),
                "rank_before": int(left["gold_rank"]),
                "rank_after": int(right["gold_rank"]),
                "rank_improvement": int(left["gold_rank"]) - int(right["gold_rank"]),
                "top1_before": left["gold_rank"] == 1,
                "top1_after": right["gold_rank"] == 1,
            })
    summary = {}
    for phase, rows in phase_rows.items():
        summary[phase] = {
            "target_positions": len(rows),
            "mean_target_logit_delta": statistics.mean(row["target_logit_delta"] for row in rows),
            "mean_target_minus_top1_delta": statistics.mean(
                row["target_minus_top1_delta"] for row in rows),
            "median_rank_before": statistics.median(row["rank_before"] for row in rows),
            "median_rank_after": statistics.median(row["rank_after"] for row in rows),
            "top1_before": sum(row["top1_before"] for row in rows),
            "top1_after": sum(row["top1_after"] for row in rows),
        }
    return {"by_phase": summary, "positions": phase_rows}


def _training_pairs(core):
    from ziwago.app.data import TokenizedDialogPair

    pairs = []
    target_ids = set()
    for item in TRAIN_EXAMPLES:
        prompt_ids = list(core.encode_text(item["prompt"]))
        response_ids = list(core.encode_text(item["response"]))
        target_ids.update(response_ids)
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_fact_three_surface_microset",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
    for token_id in sorted(target_ids | {int(core.eos_token_id)}):
        core.dendritic_plateau_readout._ensure_token_col(int(token_id))
    return pairs, len(target_ids | {int(core.eos_token_id)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_semantic_phase_alignment_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=8)
    args = parser.parse_args()

    import torch
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("Semantic phase probe must start without a checkpoint.")
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    pairs, target_columns = _training_pairs(core)

    baseline_start = _capture_chat_start(assistant, max_tokens=args.max_tokens)
    baseline = _trace_answers(assistant, baseline_start)
    training, training_credit = _train_with_credit_attribution(core, pairs)
    trained_start = _capture_chat_start(assistant, max_tokens=args.max_tokens)
    trained = _trace_answers(assistant, trained_start)

    report = {
        "schema": "ziwago.mesh_semantic_phase_alignment.v1",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "prompt": PROMPT,
        "training_microset": [{
            "prompt": row["prompt"], "response": row["response"],
        } for row in TRAIN_EXAMPLES],
        "training_target_columns_including_eos": target_columns,
        "training_modules": ["spiking", "dendritic", "hippocampus"],
        "training_summary": {key: training.get(key) for key in (
            "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_time_resolved_credit_tokens",
            "synaptic_mesh_time_resolved_credit_ticks", "synaptic_mesh_update_norm_sum",
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "elapsed_sec", "throughput_tok_per_sec")
            if key in training},
        "training_credit_attribution": training_credit,
        "gold_answers": GOLD_ANSWERS,
        "baseline_chat": baseline_start["free_run"],
        "trained_chat": trained_start["free_run"],
        "baseline": baseline,
        "after_training": trained,
        "target_score_deltas_after_minus_before": _target_score_deltas(baseline, trained),
        "interpretation_contract": {
            "same_answer_surface": False,
            "same_prompt_and_captured_chat_start_within_stage": True,
            "energy_phase_precedes_water_phase_in_all_answers": True,
            "cosine_is_descriptive_not_a_position_classifier": True,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training": report["training_summary"],
        "baseline_alignment": baseline["semantic_phase_alignment"],
        "after_training_alignment": trained["semantic_phase_alignment"],
        "training_credit_by_target_class": training_credit["by_target_class"],
        "target_score_deltas": report["target_score_deltas_after_minus_before"]["by_phase"],
        "free_run_before": baseline_start["free_run"],
        "free_run_after": trained_start["free_run"],
        "after_training_answers": {
            key: {
                "positions": value["teacher_forced"]["positions_scored"],
                "median_rank": value["teacher_forced"]["gold_rank_median"],
                "top1": value["teacher_forced"]["gold_top1_hits"],
                "top5": value["teacher_forced"]["gold_top5_hits"],
                "phase_rank_medians": value["teacher_forced"]["phase_rank_medians"],
            } for key, value in trained["answers"].items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
