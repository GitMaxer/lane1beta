#!/usr/bin/env python3
"""Factor first-step mesh logits into learned features and projector weights."""
from __future__ import annotations

import json
import gc
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROBE_DIR = str(Path(__file__).resolve().parent)
if PROBE_DIR not in sys.path:
    sys.path.insert(0, PROBE_DIR)

from mesh_balanced_openers_probe import TRAIN_ROWS  # noqa: E402
from mesh_contextual_v2_p3_three_arm_training import TRAIN_EXAMPLES  # noqa: E402
from mesh_shared_target_prompt_variation import EVAL_PROMPTS  # noqa: E402
from mesh_semantic_phase_alignment import GOLD_ANSWERS  # noqa: E402
from mesh_start_context_ablation import _capture_production_start  # noqa: E402


def _score(features, projector, token_ids, candidate_ids, reference_logits, core):
    import torch

    logits = features.reshape(-1).to(projector) @ projector
    values = logits.detach().float().cpu()
    top = torch.argsort(values, descending=True)[:10].tolist()
    candidate_scores = {}
    for name, token_id in candidate_ids.items():
        if token_id not in token_ids:
            candidate_scores[name] = {"rank": None, "logit": None}
            continue
        index = token_ids.index(token_id)
        candidate_scores[name] = {
            "rank": int((values > values[index]).sum().item()) + 1,
            "logit": float(values[index]),
        }
    return {
        "top1": core.decode_token(token_ids[int(values.argmax())]),
        "top10": [{"token": core.decode_token(token_ids[i]),
                   "token_id": int(token_ids[i]), "logit": float(values[i])}
                  for i in top],
        "candidate_scores": candidate_scores,
        "max_abs_difference_from_production_logits": float(
            (values - reference_logits.detach().float().cpu()).abs().max()),
    }


def _teacher_forced_projector_comparison(assistant, start, projector_after,
                                         projector_norm_matched):
    """Rescore identical gold-prefix mesh features under two projector matrices."""
    import torch

    from mesh_semantic_phase_alignment import GOLD_ANSWERS

    core = assistant.organism
    loop = core.spiking_language_loop
    original = core._language_token_distribution
    rows = []
    with assistant.evaluation_context():
        for answer_index, answer in enumerate(GOLD_ANSWERS):
            response_ids = list(core.encode_text(answer))
            targets = [*response_ids, int(core.eos_token_id)]
            dynamic_state = start["state"]
            for position, target_id in enumerate(targets):
                core.load_language_dynamic_state(dynamic_state)
                token_ids, reference_logits, _mesh_out, _l5 = original(
                    start["query"], targets[:position], position)
                feature = loop.last_features.detach().float().reshape(-1)
                current_logits = feature.to(projector_after) @ projector_after
                norm_logits = feature.to(projector_norm_matched) @ projector_norm_matched
                target_col = int(loop.token_to_col[int(target_id)])
                current_cpu = current_logits.detach().float().cpu()
                reference_cpu = reference_logits.detach().float().cpu()
                if not torch.allclose(current_cpu, reference_cpu, atol=2e-4, rtol=2e-4):
                    raise RuntimeError("Current projector did not reproduce production logits.")
                target_surface = core.decode_token(int(target_id))
                clean_surface = target_surface.strip()
                phase = ("eos" if int(target_id) == int(core.eos_token_id)
                         else "boundary" if clean_surface.endswith((".", "!", "?"))
                         else "content")
                rows.append({
                    "answer_index": answer_index,
                    "position": position,
                    "phase": phase,
                    "target": target_surface,
                    "current_target_rank": int(
                        (current_logits > current_logits[target_col]).sum()) + 1,
                    "norm_matched_target_rank": int(
                        (norm_logits > norm_logits[target_col]).sum()) + 1,
                    "current_top1": core.decode_token(int(token_ids[int(reference_cpu.argmax())])),
                    "norm_matched_top1": core.decode_token(
                        int(token_ids[int(norm_logits.argmax())])),
                })
                dynamic_state = core.export_language_dynamic_state(
                    include_synapse_matrices=False)
    return rows


def _install_target_event_homeostasis(loop, core):
    """Apply generic use-dependent LTP attenuation to the active output cell.

    This is a probe-only plasticity rule. It rescales the just-produced change
    to the supervised target column by 1/sqrt(target event count); it does not
    inspect token identity or punctuation class and does not alter mesh/apical
    credit. The production implementation is left untouched.
    """
    import torch

    original = loop.learn
    counts = {}
    records = []

    def learn_with_homeostasis(cortical_out, target_token, *args, **kwargs):
        target_id = int(target_token)
        target_col = loop.token_to_col.get(target_id)
        before = (loop.w_projector[:, target_col].detach().clone()
                  if target_col is not None else None)
        result = original(cortical_out, target_token, *args, **kwargs)
        if (before is not None and bool(result.get("updated", False))
                and target_col < loop.w_projector.shape[1]):
            count = int(counts.get(target_id, 0)) + 1
            gain = 1.0 / math.sqrt(float(count))
            with torch.no_grad():
                column = loop.w_projector[:, target_col]
                raw_delta = column - before
                column.copy_(before + raw_delta * gain)
            counts[target_id] = count
            records.append({
                "token_id": target_id,
                "surface": core.decode_token(target_id),
                "target_event_count": count,
                "potentiation_gain": gain,
                "raw_delta_norm": float(raw_delta.norm()),
                "applied_delta_norm": float((raw_delta * gain).norm()),
            })
        return result

    loop.learn = learn_with_homeostasis
    return original, counts, records


def _simulate_active_set_projector(projector_before, events, loop, k: int):
    """Readout-only replay with softmax competition among current top-k cells + target."""
    import torch

    if int(k) < 1:
        raise ValueError("Active-set competition needs k >= 1")
    projector = projector_before.detach().clone()
    rows = []
    for event in events:
        if not event.get("updated"):
            continue
        feature = event["feature"].to(projector).reshape(-1)
        target_id = int(event["target_token_id"])
        target_col = int(loop.token_to_col[target_id])
        logits = feature @ projector
        k_active = min(int(k), int(logits.numel()))
        active = torch.topk(logits, k=k_active).indices
        target_was_in_topk = bool((active == target_col).any())
        if not target_was_in_topk:
            active = torch.cat((active, active.new_tensor([target_col])))
        active = torch.unique(active)
        active_logits = logits.index_select(0, active)
        error = -torch.softmax(active_logits, dim=0)
        target_local = int((active == target_col).nonzero(as_tuple=False)[0, 0])
        error[target_local] += 1.0
        gain = min(2.5, max(0.0, float(event["task_modulation"])))
        alpha = float(loop.learning_rate) * gain
        update = torch.outer(feature, error) * alpha
        projector.index_add_(1, active, update)
        rows.append({
            "phase": event["phase"],
            "target_token_id": target_id,
            "target_surface": event["target_surface"],
            "active_count": int(active.numel()),
            "target_was_in_topk": target_was_in_topk,
            "target_probability_in_active_set": float(torch.softmax(active_logits, dim=0)[target_local]),
            "loss": float(-torch.log_softmax(active_logits, dim=0)[target_local]),
        })
    return projector, rows


def _phase_feature_separation(events, feature_key: str,
                              temporal_bins: int, populations_per_bin: int):
    """Measure whether mesh features contain start-vs-boundary state information.

    This is an analysis-only probe: phase labels are used to score the existing
    representation and never enter token logits, plasticity, or generation.
    Pair-held-out centroid classification avoids evaluating a prompt against a
    centroid containing that same prompt's events.
    """
    import torch
    import torch.nn.functional as F

    groups = {
        phase: [event for event in events
                if event.get("updated") and event.get("phase") == phase]
        for phase in ("start", "boundary")
    }
    pair_ids = sorted({int(event["pair_index"])
                       for phase_events in groups.values()
                       for event in phase_events
                       if int(event.get("pair_index", -1)) >= 0})
    if len(pair_ids) < 3 or any(not groups[phase] for phase in groups):
        return {"available": False, "reason": "insufficient paired start/boundary events"}

    def vector(event, bin_index=None):
        value = event[feature_key].detach().float().reshape(
            int(temporal_bins), int(populations_per_bin))
        return value.reshape(-1) if bin_index is None else value[int(bin_index)]

    def mean_pairwise_cosine(left, right, bin_index=None, different_pairs=False):
        values = []
        for a in left:
            for b in right:
                if a is b:
                    continue
                if different_pairs and int(a["pair_index"]) == int(b["pair_index"]):
                    continue
                va, vb = vector(a, bin_index), vector(b, bin_index)
                values.append(float(F.cosine_similarity(
                    va.reshape(1, -1), vb.reshape(1, -1), dim=1, eps=1e-12)[0]))
        return sum(values) / len(values) if values else None

    loo = {"correct": 0, "total": 0, "by_phase": {"start": [], "boundary": []}}
    for held_pair in pair_ids:
        train = {
            phase: [event for event in groups[phase]
                    if int(event["pair_index"]) != held_pair]
            for phase in groups
        }
        if any(not train[phase] for phase in train):
            continue
        centroids = {
            phase: F.normalize(torch.stack([vector(event) for event in train[phase]]).mean(0), dim=0)
            for phase in train
        }
        for phase in groups:
            for event in groups[phase]:
                if int(event["pair_index"]) != held_pair:
                    continue
                sample = F.normalize(vector(event), dim=0)
                scores = {candidate: float(torch.dot(sample, centroid))
                          for candidate, centroid in centroids.items()}
                predicted = max(scores, key=scores.get)
                correct = predicted == phase
                loo["correct"] += int(correct)
                loo["total"] += 1
                loo["by_phase"][phase].append(int(correct))

    per_bin = []
    for bin_index in range(int(temporal_bins)):
        start_mean = torch.stack([vector(event, bin_index) for event in groups["start"]]).mean(0)
        boundary_mean = torch.stack([vector(event, bin_index) for event in groups["boundary"]]).mean(0)
        per_bin.append({
            "bin": bin_index,
            "start_boundary_centroid_cosine": float(F.cosine_similarity(
                start_mean.reshape(1, -1), boundary_mean.reshape(1, -1), dim=1, eps=1e-12)[0]),
            "cross_pair_start_boundary_mean_cosine": mean_pairwise_cosine(
                groups["start"], groups["boundary"], bin_index, different_pairs=True),
        })
    return {
        "available": True,
        "phase_counts": {phase: len(rows) for phase, rows in groups.items()},
        "pair_count": len(pair_ids),
        "all_feature_mean_cosine": {
            "start_within_different_pairs": mean_pairwise_cosine(
                groups["start"], groups["start"], different_pairs=True),
            "boundary_within_different_pairs": mean_pairwise_cosine(
                groups["boundary"], groups["boundary"], different_pairs=True),
            "start_to_boundary_different_pairs": mean_pairwise_cosine(
                groups["start"], groups["boundary"], different_pairs=True),
        },
        "leave_one_pair_out_nearest_centroid": {
            "balanced_accuracy": (
                0.5 * sum(sum(values) / len(values) for values in loo["by_phase"].values()
                          if values) if all(loo["by_phase"].values()) else None),
            "correct": loo["correct"], "total": loo["total"],
            "accuracy_by_phase": {
                phase: sum(values) / len(values) if values else None
                for phase, values in loo["by_phase"].items()},
        },
        "per_temporal_bin": per_bin,
        "interpretation_limit": (
            "Diagnostic only on one microset/seed; phase labels are not used by the model."
        ),
    }


def main() -> int:
    import argparse
    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_spiking_readout_factorization_20261127.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--baseline-only", action="store_true",
                        help="Capture and verify baseline scores without training.")
    parser.add_argument("--target-event-homeostasis", action="store_true",
                        help="Probe generic 1/sqrt(target-event-count) output-cell LTP attenuation.")
    parser.add_argument("--track-period-credit", action="store_true",
                        help="Attribute signed period-column updates by training position.")
    parser.add_argument("--simulate-active-set-k", type=int, default=0,
                        help="Run a readout-only local-softmax replay over top-k output cells plus target.")
    parser.add_argument("--ablate-learned-recurrent-weights", action="store_true",
                        help="Compare ordinary chat with trained recurrent mesh weights replaced by their pre-training values.")
    args = parser.parse_args()

    torch.set_num_threads(4)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
        seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
    print("phase=organism_initialized", flush=True)
    core = assistant.organism
    if assistant.loaded_checkpoint_info:
        raise RuntimeError("Readout factorization requires a fresh organism.")
    loop = core.spiking_language_loop
    loop.ensure_tokens(sorted(core._id_to_token_raw))

    pairs = []
    target_ids: set[int] = set()
    train_rows = []
    for prompt, response in TRAIN_ROWS:
        prompt_ids = list(core.encode_text(prompt))
        response_ids = list(core.encode_text(response))
        target_ids.update(int(token_id) for token_id in response_ids)
        pairs.append(TokenizedDialogPair(
            source_dataset="camel_balanced_openers_microset",
            stimulus_ids=prompt_ids, response_ids=response_ids,
            quality_reward_hint=1.0, split="train"))
        train_rows.append({"prompt": prompt, "response": response,
                           "prompt_bpe": len(prompt_ids), "target_bpe": len(response_ids)})

    shared_columns = {
        int(token_id)
        for item in TRAIN_EXAMPLES
        for token_id in core.encode_text(item["response"])
    } | target_ids | {int(core.eos_token_id)}
    for answer in GOLD_ANSWERS:
        shared_columns.update(int(token_id) for token_id in core.encode_text(answer))
    for token_id in sorted(shared_columns):
        core.dendritic_plateau_readout._ensure_token_col(token_id)

    token_ids_before = list(loop.token_ids)
    candidate_ids = {
        "period": next(int(token_id) for token_id in core.encode_text(GOLD_ANSWERS[0])
                        if core.decode_token(int(token_id)).strip() == "."),
        "Camels": int(core.encode_text(GOLD_ANSWERS[0])[0]),
        "Hump": int(core.encode_text(GOLD_ANSWERS[1])[0]),
        "Fat": int(core.encode_text(GOLD_ANSWERS[2])[0]),
    }
    baseline = {}
    for name, prompt in EVAL_PROMPTS.items():
        start = _capture_production_start(assistant, prompt, args.max_tokens)
        baseline[name] = {
            "first_features": start["first_features"].detach().float().cpu().clone(),
            "first_logits": start["first_logits"].detach().float().cpu().clone(),
            "chat_first_winner": start["chat_first_winner"],
            "free_run": dict(start["free_run"]),
        }
        del start
    gc.collect()
    print("phase=baseline_captured", flush=True)
    projector_before = loop.w_projector.detach().float().cpu().clone()
    synaptic_mesh = core.moe_cortex.synaptic_mesh
    recurrent_weights_before = synaptic_mesh.recurrent_connection_weights.detach().float().cpu().clone()
    for item in baseline.values():
        reconstructed = item["first_features"] @ projector_before
        max_abs = float((reconstructed - item["first_logits"]).abs().max())
        if not torch.allclose(reconstructed, item["first_logits"], atol=2e-4, rtol=2e-4):
            raise RuntimeError(
                f"Baseline feature × projector does not reproduce mesh logits; max_abs={max_abs}")
    if args.baseline_only:
        print(json.dumps({
            "baseline_only": True,
            "projector_shape": list(projector_before.shape),
            "results": {name: {
                "top1": item["chat_first_winner"],
                "feature_norm": float(item["first_features"].norm()),
                "max_abs_reconstruction_error": float(
                    (item["first_features"] @ projector_before - item["first_logits"]).abs().max()),
            } for name, item in baseline.items()},
        }, indent=2, ensure_ascii=False))
        return 0

    print("phase=training_start", flush=True)
    homeostasis = None
    period_credit = None
    component_original = None
    learn_monitor_original = None
    track_period_events = bool(args.track_period_credit or args.simulate_active_set_k > 0)
    if args.simulate_active_set_k < 0:
        raise ValueError("--simulate-active-set-k must be >= 0")
    if args.target_event_homeostasis:
        original_learn, target_event_counts, homeostasis_records = (
            _install_target_event_homeostasis(loop, core))
        homeostasis = {
            "rule": "target_column_ltp_gain=1/sqrt(cumulative_successful_target_updates)",
            "token_event_counts": target_event_counts,
            "records": homeostasis_records,
        }
    else:
        original_learn = None
    if track_period_events:
        if args.target_event_homeostasis:
            raise ValueError("Credit attribution and target-event homeostasis must be separate arms.")
        component_original = core._language_token_components
        learn_monitor_original = loop.learn
        period_id = int(candidate_ids["period"])
        period_col = int(loop.token_to_col[period_id])
        period_before = loop.w_projector[:, period_col].detach().clone()
        pair_position = {"pair": -1, "position": -1}
        target_phases = []
        for pair in pairs:
            phases = []
            for token_id in pair.response_ids:
                surface = core.decode_token(int(token_id)).strip()
                phases.append("boundary" if surface.endswith((".", "!", "?"))
                              else "content")
            phases.append("eos")
            target_phases.append(phases)
        period_credit = {"events": [], "period_token_id": period_id}

        def observe_components(*component_args, **component_kwargs):
            position = int(component_kwargs.get(
                "pos", component_args[2] if len(component_args) > 2 else -1))
            if position == 0:
                pair_position["pair"] += 1
            result = component_original(*component_args, **component_kwargs)
            pair_position["position"] = position
            return result

        def observe_period_column(cortical_out, target_token, *learn_args, **learn_kwargs):
            before_column = loop.w_projector[:, period_col].detach().clone()
            mesh = core.moe_cortex.synaptic_mesh
            recurrent_weights_before = mesh.recurrent_connection_weights.detach().float().cpu().clone()
            zonal_weights_before = mesh.zone_connection_weights.detach().float().cpu().clone()
            pair_index = int(pair_position["pair"])
            position = int(pair_position["position"])
            target_surface = core.decode_token(int(target_token))
            task_modulation = float(learn_kwargs.get(
                "task_modulation", learn_args[1] if len(learn_args) > 1 else 1.0))
            phase = (target_phases[pair_index][position]
                     if 0 <= pair_index < len(target_phases)
                     and 0 <= position < len(target_phases[pair_index]) else "unmatched")
            result = learn_monitor_original(
                cortical_out, target_token, *learn_args, **learn_kwargs)
            feature = loop.last_features.detach().float().cpu().clone()
            delta = (loop.w_projector[:, period_col].detach() - before_column).float().cpu()
            recurrent_weight_delta = (
                mesh.recurrent_connection_weights.detach().float().cpu()
                - recurrent_weights_before)
            zonal_weight_delta = (
                mesh.zone_connection_weights.detach().float().cpu() - zonal_weights_before)
            mesh_tick_telemetry = []
            for frame in tuple(getattr(cortical_out, "zone_event_frames", ())):
                recurrent_telemetry = dict(
                    getattr(frame, "recurrent_telemetry", {}) or {})
                mesh_tick_telemetry.append(dict(
                    recurrent_telemetry.get("synaptic_mesh", {}) or {}))
            period_error = float(loop.last_token_error[period_col])
            period_probability = (1.0 - period_error
                                  if int(target_token) == period_id else -period_error)
            period_credit["events"].append({
                "pair_index": pair_index,
                "position": position,
                "phase": "start" if position == 0 and phase == "content" else phase,
                "target_token_id": int(target_token),
                "target_surface": target_surface,
                "task_modulation": task_modulation,
                "period_probability_before_update": period_probability,
                "updated": bool(result.get("updated", False)),
                "feature": feature,
                "raw_mesh_bins": loop.last_mesh_population_bins.detach().float().cpu().clone(),
                "period_column_delta": delta,
                "mesh_tick_telemetry": mesh_tick_telemetry,
                "recurrent_weight_delta_norm": float(recurrent_weight_delta.norm()),
                "recurrent_weight_delta_l1": float(recurrent_weight_delta.abs().sum()),
                "zonal_weight_delta_norm": float(zonal_weight_delta.norm()),
                "zonal_weight_delta_l1": float(zonal_weight_delta.abs().sum()),
            })
            return result

        core._language_token_components = observe_components
        loop.learn = observe_period_column
    try:
        training = core.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=1, training_modules=["spiking"])
    finally:
        if original_learn is not None:
            loop.learn = original_learn
        if learn_monitor_original is not None:
            loop.learn = learn_monitor_original
        if component_original is not None:
            core._language_token_components = component_original
    if homeostasis is not None:
        homeostasis["token_event_counts"] = {
            core.decode_token(int(token_id)): int(count)
            for token_id, count in homeostasis["token_event_counts"].items()
        }
    print("phase=training_complete", flush=True)
    token_ids_after = list(loop.token_ids)
    projector_after = loop.w_projector.detach().float().cpu().clone()
    recurrent_weights_after = synaptic_mesh.recurrent_connection_weights.detach().float().cpu().clone()
    if token_ids_after != token_ids_before or projector_after.shape != projector_before.shape:
        raise RuntimeError("Decoder vocabulary changed during the controlled training scope.")
    norms_before = projector_before.norm(dim=0).clamp_min(1e-12)
    norms_after = projector_after.norm(dim=0).clamp_min(1e-12)
    # Diagnostic counterfactual only: remove learned output-column magnitude
    # drift, preserving each post-training column's direction.
    projector_norm_matched = projector_after * (norms_before / norms_after).unsqueeze(0)
    bins = int(loop.temporal_bins)
    latent = int(loop.latent_populations)
    if projector_before.shape[0] != bins * latent:
        raise RuntimeError("Projector rows do not match the temporal-bin layout.")
    before_by_bin = projector_before.reshape(bins, latent, -1)
    after_by_bin = projector_after.reshape(bins, latent, -1)
    norms_before_by_bin = before_by_bin.norm(dim=1).clamp_min(1e-12)
    norms_after_by_bin = after_by_bin.norm(dim=1).clamp_min(1e-12)
    projector_bin_norm_matched = (
        after_by_bin * (norms_before_by_bin / norms_after_by_bin).unsqueeze(1)
    ).reshape_as(projector_after)
    after = {}
    after_starts = {}
    for name, prompt in EVAL_PROMPTS.items():
        start = _capture_production_start(assistant, prompt, args.max_tokens)
        after_starts[name] = start
        after[name] = {
            "first_features": start["first_features"].detach().float().cpu().clone(),
            "first_logits": start["first_logits"].detach().float().cpu().clone(),
            "chat_first_winner": start["chat_first_winner"],
            "free_run": dict(start["free_run"]),
        }
        del start
    gc.collect()
    print("phase=after_capture_complete", flush=True)

    recurrent_weight_ablation = None
    if args.ablate_learned_recurrent_weights:
        learned_weights_live = synaptic_mesh.recurrent_connection_weights.detach().clone()
        ablated_starts = {}
        with torch.no_grad():
            synaptic_mesh.recurrent_connection_weights.copy_(
                recurrent_weights_before.to(synaptic_mesh.recurrent_connection_weights))
        try:
            for name, prompt in EVAL_PROMPTS.items():
                ablated_starts[name] = _capture_production_start(
                    assistant, prompt, args.max_tokens)
        finally:
            with torch.no_grad():
                synaptic_mesh.recurrent_connection_weights.copy_(learned_weights_live)
        recurrent_weight_ablation = {
            "description": (
                "Same fresh trained organism and ordinary chat path; only recurrent_connection_weights "
                "are restored to pre-training values. evaluation_context restores the same dynamic "
                "start and RNG for each trained/ablated call. Other learned weights remain trained."),
            "trained_vs_initial_recurrent_weight_delta_norm": float(
                (recurrent_weights_after - recurrent_weights_before).norm()),
            "evaluation": {},
        }
        for name, ablated in ablated_starts.items():
            trained = after_starts[name]
            trained_logits = trained["first_logits"].detach().float().cpu()
            ablated_logits = ablated["first_logits"].detach().float().cpu()
            if trained["first_ids"] != ablated["first_ids"]:
                raise RuntimeError("Decoder token order changed during recurrent-weight ablation.")
            scored = _score(
                ablated["first_features"], projector_after, token_ids_after,
                candidate_ids, ablated_logits, core)
            recurrent_weight_ablation["evaluation"][name] = {
                "trained_first_winner": trained["chat_first_winner"],
                "recurrent_weights_initial_first_winner": ablated["chat_first_winner"],
                "trained_first_logits_vs_initial_recurrent_weights_l2_delta": float(
                    (trained_logits - ablated_logits).norm()),
                "trained_first_logits_vs_initial_recurrent_weights_max_abs_delta": float(
                    (trained_logits - ablated_logits).abs().max()),
                "initial_recurrent_weights_candidate_scores": scored["candidate_scores"],
                "trained_free_run": dict(trained["free_run"]),
                "initial_recurrent_weights_free_run": dict(ablated["free_run"]),
            }

    decomposition = {}
    for query_name in EVAL_PROMPTS:
        before_item = baseline[query_name]
        after_item = after[query_name]
        f0 = before_item["first_features"].reshape(-1)
        f1 = after_item["first_features"].reshape(-1)
        if f0.shape != f1.shape:
            raise RuntimeError("First-step mesh feature shape changed across training.")
        reference = {
            "before": _score(f0, projector_before, token_ids_before, candidate_ids,
                             before_item["first_logits"], core),
            "projector_updated_only": _score(f0, projector_after, token_ids_after,
                                              candidate_ids, before_item["first_logits"], core),
            "features_updated_only": _score(f1, projector_before, token_ids_before,
                                            candidate_ids, after_item["first_logits"], core),
            "after": _score(f1, projector_after, token_ids_after, candidate_ids,
                            after_item["first_logits"], core),
            "after_column_norm_matched": _score(
                f1, projector_norm_matched, token_ids_after, candidate_ids,
                after_item["first_logits"], core),
            "after_temporal_bin_norm_matched": _score(
                f1, projector_bin_norm_matched, token_ids_after, candidate_ids,
                after_item["first_logits"], core),
        }
        column_delta = {}
        for label, token_id in candidate_ids.items():
            index = loop.token_to_col.get(int(token_id))
            column_delta[label] = (float((projector_after[:, index]
                                          - projector_before[:, index]).norm())
                                   if index is not None else None)
        cosine = float(torch.nn.functional.cosine_similarity(
            f0.unsqueeze(0), f1.unsqueeze(0), dim=1, eps=1e-12)[0])
        decomposition[query_name] = {
            "prompt": EVAL_PROMPTS[query_name],
            "ordinary_before": before_item["free_run"],
            "ordinary_after": after_item["free_run"],
            "production_first_winner_before": before_item["chat_first_winner"],
            "production_first_winner_after": after_item["chat_first_winner"],
            "features_before_norm": float(f0.norm()),
            "features_after_norm": float(f1.norm()),
            "feature_cosine_before_after": cosine,
            "factorial_scores": reference,
            "projector_column_delta_norms": column_delta,
        }

    boundary_contexts = {
        name: _teacher_forced_projector_comparison(
            assistant, after_starts[name], projector_after, projector_norm_matched)
        for name in EVAL_PROMPTS
    }
    temporal_bin_boundary_contexts = {
        name: _teacher_forced_projector_comparison(
            assistant, after_starts[name], projector_after, projector_bin_norm_matched)
        for name in EVAL_PROMPTS
    }
    candidate_column_norms = {}
    for label, token_id in candidate_ids.items():
        index = loop.token_to_col[int(token_id)]
        candidate_column_norms[label] = {
            "before": float(norms_before[index]),
            "after": float(norms_after[index]),
            "after_to_before_ratio": float(norms_after[index] / norms_before[index]),
            "per_temporal_bin": [
                {
                    "before": float(norms_before_by_bin[bin_index, index]),
                    "after": float(norms_after_by_bin[bin_index, index]),
                    "after_to_before_ratio": float(
                        norms_after_by_bin[bin_index, index]
                        / norms_before_by_bin[bin_index, index]),
                }
                for bin_index in range(bins)
            ],
        }
    period_credit_summary = None
    if period_credit is not None:
        groups = ("start", "content", "boundary", "eos", "unmatched")
        period_events = period_credit["events"]
        period_delta_observed = (
            projector_after[:, period_col] - period_before.detach().float().cpu())
        period_delta_traced = torch.stack(
            [event["period_column_delta"] for event in period_events]).sum(dim=0)
        delta_reconstruction_error = float((period_delta_observed - period_delta_traced).abs().max())
        if delta_reconstruction_error > 2e-5:
            raise RuntimeError(
                f"Period-column event deltas do not reconstruct observed change: {delta_reconstruction_error}")
        projections = {}
        for query_name in EVAL_PROMPTS:
            projections[query_name] = {}
            for feature_label, eval_feature in (
                    ("before_start", baseline[query_name]["first_features"].reshape(-1)),
                    ("after_start", after[query_name]["first_features"].reshape(-1))):
                by_group = {}
                for group in groups:
                    rows = [event for event in period_events if event["phase"] == group]
                    total = 0.0
                    per_bin = [0.0] * int(loop.temporal_bins)
                    cosines = []
                    for event in rows:
                        feature = event["feature"].reshape(-1)
                        delta = event["period_column_delta"].reshape(-1)
                        total += float(torch.dot(eval_feature, delta))
                        for bin_index in range(int(loop.temporal_bins)):
                            start_index = bin_index * int(loop.latent_populations)
                            end_index = start_index + int(loop.latent_populations)
                            per_bin[bin_index] += float(torch.dot(
                                eval_feature[start_index:end_index],
                                delta[start_index:end_index]))
                        cosine = torch.nn.functional.cosine_similarity(
                            eval_feature.reshape(1, -1), feature.reshape(1, -1), dim=1,
                            eps=1e-12)[0]
                        cosines.append(float(cosine))
                    by_group[group] = {
                        "event_count": len(rows),
                        "start_logit_delta": total,
                        "start_logit_delta_by_temporal_bin": per_bin,
                        "mean_event_feature_cosine_to_eval_start": (
                            sum(cosines) / len(cosines) if cosines else None),
                    }
                projections[query_name][feature_label] = by_group
        period_credit_summary = {
            "event_count": len(period_events),
            "phase_event_counts": {
                group: sum(event["phase"] == group for event in period_events)
                for group in groups},
            "decoder_feature_phase_separation": _phase_feature_separation(
                period_events, "feature", int(loop.temporal_bins),
                int(loop.latent_populations)),
            "raw_mesh_bin_phase_separation": _phase_feature_separation(
                period_events, "raw_mesh_bins", int(loop.temporal_bins),
                int(loop.n_spikes)),
            "recurrent_path_by_phase": {},
            "period_column_delta_reconstruction_max_abs_error": delta_reconstruction_error,
            "observed_period_column_delta_norm": float(period_delta_observed.norm()),
            "event_trace_period_column_delta_norm": float(period_delta_traced.norm()),
            "period_probability_before_update_by_phase": {
                group: {
                    "count": sum(event["phase"] == group for event in period_events),
                    "mean": (
                        sum(event["period_probability_before_update"] for event in period_events
                            if event["phase"] == group)
                        / max(1, sum(event["phase"] == group for event in period_events))),
                    "max": max((event["period_probability_before_update"]
                                for event in period_events if event["phase"] == group),
                               default=None),
                }
                for group in groups
            },
            "period_logit_change_at_eval_start_by_phase": projections,
        }
        recurrent_metric_names = (
            "recurrent_candidate_norm", "recurrent_identity_component_norm",
            "recurrent_graph_component_norm", "recurrent_graph_l2_fraction",
            "recurrent_branch_selected_fraction", "recurrent_graph_norm_when_selected",
            "zonal_winner_overrides_recurrence_fraction",
        )
        for group in groups:
            rows = [event for event in period_events
                    if event["phase"] == group and event.get("updated")]
            tick_rows = [tick for event in rows for tick in event.get("mesh_tick_telemetry", [])]
            recurrent_path = {
                "event_count": len(rows),
                "mesh_tick_count": len(tick_rows),
                "mean_tick_telemetry": {
                    name: (sum(float(tick[name]) for tick in tick_rows if name in tick)
                           / max(1, sum(name in tick for tick in tick_rows)))
                    for name in recurrent_metric_names
                },
            }
            for path_name in ("recurrent", "zonal"):
                norms = [float(event.get(f"{path_name}_weight_delta_norm", 0.0))
                         for event in rows]
                l1 = [float(event.get(f"{path_name}_weight_delta_l1", 0.0))
                      for event in rows]
                recurrent_path[f"{path_name}_weight_delta_norm_sum"] = sum(norms)
                recurrent_path[f"{path_name}_weight_delta_norm_mean"] = (
                    sum(norms) / max(1, len(norms)))
                recurrent_path[f"{path_name}_weight_delta_l1_sum"] = sum(l1)
            period_credit_summary["recurrent_path_by_phase"][group] = recurrent_path

    active_set_diagnostic = None
    if args.simulate_active_set_k > 0:
        if period_credit is None:
            raise RuntimeError("Active-set replay requires the saved training event stream.")
        active_projector, active_rows = _simulate_active_set_projector(
            projector_before, period_credit["events"], loop,
            args.simulate_active_set_k)
        active_starts = {}
        active_free_runs = {}
        active_boundary_contexts = {}
        live_projector = loop.w_projector
        loop.w_projector = active_projector.to(
            device=live_projector.device, dtype=live_projector.dtype)
        try:
            for name, prompt in EVAL_PROMPTS.items():
                start = _capture_production_start(assistant, prompt, args.max_tokens)
                active_starts[name] = start
                active_free_runs[name] = dict(start["free_run"])
            active_boundary_contexts = {
                name: _teacher_forced_projector_comparison(
                    assistant, active_starts[name], active_projector, active_projector)
                for name in EVAL_PROMPTS
            }
        finally:
            loop.w_projector = live_projector
        active_evaluation = {}
        for name, start in active_starts.items():
            features = start["first_features"].detach().float().cpu().reshape(-1)
            logits = features @ active_projector
            active_evaluation[name] = {
                "first_top1": core.decode_token(int(start["first_ids"][int(logits.argmax())])),
                "candidate_scores": _score(
                    features, active_projector, token_ids_after, candidate_ids, logits, core
                )["candidate_scores"],
                "free_run": active_free_runs[name],
                "teacher_forced_positions": active_boundary_contexts[name],
            }
        phase_rows = {}
        for group in ("start", "content", "boundary", "eos", "unmatched"):
            rows = [row for row in active_rows if row["phase"] == group]
            phase_rows[group] = {
                "count": len(rows),
                "target_in_topk_count": sum(row["target_was_in_topk"] for row in rows),
                "mean_active_target_probability": (
                    sum(row["target_probability_in_active_set"] for row in rows)
                    / len(rows) if rows else None),
                "mean_active_set_nll": (
                    sum(row["loss"] for row in rows) / len(rows) if rows else None),
            }
        active_set_diagnostic = {
            "description": "Readout-only replay over the current top-k mesh output cells plus the gold target. Training features are frozen to the observed full-softmax SNN event stream; mesh/apical/temporal plasticity is not replayed.",
            "k": int(args.simulate_active_set_k),
            "active_set_counts_by_phase": phase_rows,
            "projector_delta_norm_from_initial": float((active_projector - projector_before).norm()),
            "evaluation": active_evaluation,
        }

    report = {
        "schema": "ziwago.mesh_spiking_readout_factorization.v3",
        "checkpoint_loaded": False,
        "seed": int(args.seed),
        "training_modules": ["spiking"],
        "training_plasticity_probe": homeostasis,
        "period_credit_attribution": period_credit_summary,
        "active_set_competition_counterfactual": active_set_diagnostic,
        "learned_recurrent_weight_ablation": recurrent_weight_ablation,
        "training_examples": train_rows,
        "candidate_ids": candidate_ids,
        "decoder_vocab_size": len(token_ids_after),
        "projector_shape": list(projector_after.shape),
        "projector_total_delta_norm": float((projector_after - projector_before).norm()),
        "candidate_column_norms": candidate_column_norms,
        "norm_matched_counterfactual": {
            "description": "Post-training columns rescaled to their own pre-training L2 norms; diagnostic only, not applied to production.",
            "teacher_forced_positions": boundary_contexts,
        },
        "temporal_bin_norm_matched_counterfactual": {
            "description": "Each token output column is rescaled per temporal feature bin to its own pre-training bin norm; diagnostic only, not applied to production.",
            "teacher_forced_positions": temporal_bin_boundary_contexts,
        },
        "training_summary": {key: training.get(key) for key in (
            "pairs", "tokens_trained", "spiking_token_updates",
            "spiking_neural_spike_tokens", "spiking_feature_nonzero_tokens",
            "synaptic_mesh_time_resolved_credit_tokens",
            "synaptic_mesh_time_resolved_credit_ticks", "synaptic_mesh_update_norm_sum",
            "hippocampal_episode_store_attempts", "hippocampal_episodes_trained",
            "physiology_blocked_pairs", "elapsed_sec") if key in training},
        "decomposition": decomposition,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "training_summary": report["training_summary"],
        "projector_total_delta_norm": report["projector_total_delta_norm"],
        "results": {q: {
            "ordinary_before": x["ordinary_before"]["text"],
            "ordinary_after": x["ordinary_after"]["text"],
            "feature_cosine": x["feature_cosine_before_after"],
            "top1": {k:v["top1"] for k,v in x["factorial_scores"].items()},
            "candidate_ranks": {k:{n:v["rank"] for n,v in score["candidate_scores"].items()}
                                for k,score in x["factorial_scores"].items()},
            "norm_matched_top1": x["factorial_scores"]["after_column_norm_matched"]["top1"],
            "norm_matched_ranks": {n:v["rank"] for n,v in x["factorial_scores"]["after_column_norm_matched"]["candidate_scores"].items()},
            "temporal_bin_norm_matched_top1": x["factorial_scores"]["after_temporal_bin_norm_matched"]["top1"],
            "temporal_bin_norm_matched_ranks": {n:v["rank"] for n,v in x["factorial_scores"]["after_temporal_bin_norm_matched"]["candidate_scores"].items()},
        } for q,x in decomposition.items()},
        "candidate_column_norms": candidate_column_norms,
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
