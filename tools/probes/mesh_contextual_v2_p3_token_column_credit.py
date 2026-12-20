#!/usr/bin/env python3
"""Per-token projector-credit ledger for spiking-only and joint learning.

Probe-only. Starts fresh organisms with one shared seed, trains the same three
camel-fact pairs, and records watched output-column changes event by event.
Run through tools/limited_run.py; this is not a corpus benchmark.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAIN_EXAMPLES = [
    {
        "prompt": "Why can camels survive for long without water?",
        "response": "Camels store fat in their humps and use it as an energy reserve. Their bodies also conserve water efficiently.",
        "source_note": "Dolly-15k line 3 fact, concise paraphrase",
    },
    {
        "prompt": "How do camels endure long dry periods?",
        "response": "A camel can draw energy from fat stored in its hump, while its body reduces water loss.",
        "source_note": "paraphrase variation of Dolly-15k line 3 fact",
    },
    {
        "prompt": "What helps camels go for a long time between water sources?",
        "response": "Stored hump fat provides energy, and water-conserving adaptations help camels endure dry conditions.",
        "source_note": "paraphrase variation of Dolly-15k line 3 fact",
    },
]
ARM_SCOPES = {
    "spiking_only": ["spiking"],
    "joint": ["spiking", "hippocampus"],
}
PROMPT = TRAIN_EXAMPLES[0]["prompt"]


def _resolve_watch_tokens(core, first_target_id: int, response_token_ids) -> dict[str, int]:
    watched = {"first_target_cam": int(first_target_id), "eos": int(core.eos_token_id)}
    # Sentence-final punctuation is BPE-context-sensitive. Watch the actual
    # target ID observed in the encoded responses rather than encoding "."
    # in isolation (which may produce a different whitespace-prefixed token).
    period_ids = sorted({int(token_id) for ids in response_token_ids for token_id in ids
                         if core.decode_token(int(token_id)).strip() == "."})
    if not period_ids:
        raise RuntimeError("No sentence-ending period BPE found in training responses")
    for token_id in period_ids:
        label = "period" if len(period_ids) == 1 else f"period_{token_id}"
        watched[label] = token_id
    for label, surface in (
        ("water", " water"),
        ("energy", " energy"),
        ("fat", " fat"),
        ("hump", " hump"),
    ):
        ids = core.encode_text(surface)
        if len(ids) != 1:
            raise RuntimeError(f"Expected one BPE for watch token {surface!r}; got {ids}")
        watched[label] = int(ids[0])
    if len(set(watched.values())) != len(watched):
        raise RuntimeError(f"Watched token IDs unexpectedly alias: {watched}")
    return watched


def _first_position_scores(core, watch_ids: dict[str, int]) -> dict[str, Any]:
    """Observe the production full-vocabulary mesh at the prompt/position 0."""
    import torch

    q_raw = core.compute_stimulus_vec64(core.encode_text(PROMPT))
    q_vec, _, _ = core._prepare_language_query(PROMPT, q_raw, use_ngrams=core.use_ngrams)
    token_ids, logits, _, _ = core._language_token_distribution(q_vec, [], 0, use_tdr=True)
    order_all = torch.argsort(logits.detach().float(), descending=True).tolist()
    rank_by_id = {
        int(token_ids[index]): rank for rank, index in enumerate(order_all, start=1)
    }
    score_by_id = {int(token): float(logits[index]) for index, token in enumerate(token_ids)}
    target_id = int(watch_ids["first_target_cam"])
    if target_id not in score_by_id:
        raise RuntimeError("First gold BPE is absent from the production decoder vocabulary")
    order = order_all[:12]
    top = [{
        "rank": i + 1,
        "token_id": int(token_ids[index]),
        "surface": core.decode_token(int(token_ids[index])),
        "score": float(logits[index]),
    } for i, index in enumerate(order)]
    watched_scores = {}
    for label, token_id in watch_ids.items():
        token_id = int(token_id)
        watched_scores[label] = {
            "token_id": token_id,
            "surface": core.decode_token(token_id),
            "rank": rank_by_id.get(token_id),
            "score": score_by_id.get(token_id),
        }
    return {
        "candidate_count": len(token_ids),
        "target_rank": rank_by_id[target_id],
        "target_score": score_by_id[target_id],
        "first_token_nll": float(-torch.log_softmax(logits, dim=0)[token_ids.index(target_id)]),
        "top12": top,
        "watched_token_scores": watched_scores,
    }


def _capture_teacher_forced_feature_trace(core, pair, *, stage: str) -> dict[str, Any]:
    """Measure mesh feature similarity across one gold response path."""
    import torch

    prompt = core.decode_tokens(pair.stimulus_ids).strip()
    q_raw = core.compute_stimulus_vec64(pair.stimulus_ids)
    q_vec, _, _ = core._prepare_language_query(
        prompt, q_raw, use_ngrams=core.use_ngrams)
    targets = [*pair.response_ids, int(core.eos_token_id)]
    first_feature = None
    first_mesh_state = None
    records = []
    for pos, target_id in enumerate(targets):
        token_ids, logits, cortical_out, _ = core._language_token_distribution(
            q_vec, targets[:pos], pos, use_tdr=True)
        feature = core.spiking_language_loop.last_features.detach().float().reshape(-1)
        mesh_state = core.moe_cortex.synaptic_mesh.population_state.detach().float().reshape(-1)
        if first_feature is None:
            first_feature = feature.clone()
            first_mesh_state = mesh_state.clone()
        cosine = torch.nn.functional.cosine_similarity(
            feature.unsqueeze(0), first_feature.unsqueeze(0), dim=1)[0]
        mesh_state_cosine = torch.nn.functional.cosine_similarity(
            mesh_state.unsqueeze(0), first_mesh_state.unsqueeze(0), dim=1)[0]
        target_position = token_ids.index(int(target_id))
        target_logit = logits[target_position].detach()
        target_rank = int((logits.detach() > target_logit).sum().item()) + 1
        records.append({
            "position": int(pos),
            "gold_target_id": int(target_id),
            "gold_target_surface": core.decode_token(int(target_id)),
            "feature_norm": float(feature.norm()),
            "cosine_to_pos0_feature": float(cosine),
            "mesh_population_state_norm": float(mesh_state.norm()),
            "cosine_to_pos0_mesh_population_state": float(mesh_state_cosine),
            "gold_rank_in_full_mesh_vocabulary": target_rank,
            "gold_raw_logit": float(target_logit),
            "spike_count": float(cortical_out.spike_count_window.sum()),
            "actual_dwell_ticks": int(
                (getattr(cortical_out, "dwell_telemetry", {}) or {}).get(
                    "actual_ticks", 0)),
        })
    period_rows = [row for row in records
                   if row["gold_target_surface"].strip() == "."]
    eos_rows = [row for row in records
                if row["gold_target_id"] == int(core.eos_token_id)]
    return {
        "status": "captured_same_dynamic_start",
        "stage": str(stage),
        "reference_position": 0,
        "mean_period_cosine_to_pos0": (
            sum(row["cosine_to_pos0_feature"] for row in period_rows) /
            len(period_rows) if period_rows else None),
        "mean_period_mesh_state_cosine_to_pos0": (
            sum(row["cosine_to_pos0_mesh_population_state"] for row in period_rows) /
            len(period_rows) if period_rows else None),
        "eos_cosine_to_pos0": (
            eos_rows[0]["cosine_to_pos0_feature"] if eos_rows else None),
        "eos_mesh_state_cosine_to_pos0": (
            eos_rows[0]["cosine_to_pos0_mesh_population_state"] if eos_rows else None),
        "position_rows": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p3_token_column_credit_20261126.json")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--phase", choices=("baseline", "trained"), default="trained")
    parser.add_argument("--pair-limit", type=int, default=0,
                        help="Use only the first N fixed microset pairs; 0 means all.")
    parser.add_argument("--arm", choices=tuple(ARM_SCOPES), default=None,
                        help="Run one training arm instead of all configured arms.")
    parser.add_argument("--baseline-report", type=Path,
                        default=ROOT / "runs" / "mesh_contextual_v2_p3_token_column_credit_baseline_20261126.json")
    parser.add_argument(
        "--same-state-first-position", action="store_true",
        help=("Restore the same lightweight dynamic snapshot before pre/post first-position "
              "scoring; may increase peak RAM."),
    )
    parser.add_argument(
        "--capture-position-similarity", action="store_true",
        help=("After same-state scoring, trace decoder features and mesh population-state "
              "cosines along the gold response."),
    )
    parser.add_argument(
        "--capture-recurrent-credit", action="store_true",
        help=("Record per-target recurrent eligibility carryover and actual zonal/recurrent "
              "mesh weight deltas during training."),
    )
    args = parser.parse_args()
    if args.pair_limit < 0:
        parser.error("--pair-limit must be non-negative")
    if (args.capture_position_similarity and args.phase == "trained"
            and not args.same_state_first_position):
        parser.error("trained --capture-position-similarity requires --same-state-first-position")
    training_examples = (TRAIN_EXAMPLES[:args.pair_limit]
                         if args.pair_limit else TRAIN_EXAMPLES)
    if not training_examples:
        parser.error("the selected microset is empty")
    arm_scopes = (ARM_SCOPES if args.arm is None else
                  {args.arm: ARM_SCOPES[args.arm]})

    import torch
    from ziwago.app.data import TokenizedDialogPair
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    torch.set_num_threads(4)
    source_hash = hashlib.sha256(json.dumps(
        training_examples, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    reports: dict[str, Any] = {}
    started = time.perf_counter()

    if args.phase == "baseline":
        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
            seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
        core = assistant.organism
        if assistant.loaded_checkpoint_info:
            raise RuntimeError("baseline: expected a fresh no-checkpoint organism")
        core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
        target_ids = set()
        baseline_response_ids = []
        for item in training_examples:
            response_ids = core.encode_text(item["response"])
            baseline_response_ids.append(response_ids)
            target_ids.update(response_ids)
        for token_id in sorted(target_ids | {int(core.eos_token_id)}):
            core.dendritic_plateau_readout._ensure_token_col(int(token_id))
        first_target_id = int(core.encode_text(training_examples[0]["response"])[0])
        watch_ids = _resolve_watch_tokens(core, first_target_id, baseline_response_ids)
        baseline_dynamic_state = (
            core.export_language_dynamic_state(include_synapse_matrices=False)
            if args.capture_position_similarity else None)
        baseline_scores = _first_position_scores(core, watch_ids)
        baseline_feature_trace = None
        if baseline_dynamic_state is not None:
            core.load_language_dynamic_state(baseline_dynamic_state)
            baseline_pair = TokenizedDialogPair(
                source_dataset="dolly15k_line3_paraphrase_microset",
                stimulus_ids=list(core.encode_text(training_examples[0]["prompt"])),
                response_ids=list(baseline_response_ids[0]),
                quality_reward_hint=1.0, split="train")
            baseline_feature_trace = _capture_teacher_forced_feature_trace(
                core, baseline_pair, stage="untrained")
        report = {
            "schema": "ziwago.mesh_contextual_v2_p3_token_column_credit_baseline.v1",
            "phase": "untrained_baseline",
            "checkpoint_loaded": False,
            "seed": int(args.seed),
            "training_microset_sha256": source_hash,
            "watched_tokens": {
                label: {"token_id": int(token_id), "surface": core.decode_token(int(token_id))}
                for label, token_id in watch_ids.items()},
            "first_position_scores": baseline_scores,
            "teacher_forced_position_feature_trace": baseline_feature_trace,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    baseline_report = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    if (int(baseline_report.get("seed", -1)) != int(args.seed)
            or baseline_report.get("training_microset_sha256") != source_hash
            or baseline_report.get("checkpoint_loaded") is not False):
        raise RuntimeError("Baseline report seed/data/checkpoint contract does not match")
    baseline_scores = baseline_report["first_position_scores"]

    for arm_name, modules in arm_scopes.items():
        assistant = ZiwagoBiologicalSNNAssistant(
            root=ROOT, checkpoint_path=None, workers=1, cpu_threads=4,
            seed=args.seed, auto_load_checkpoint=False, runtime_version=20)
        core = assistant.organism
        if assistant.loaded_checkpoint_info:
            raise RuntimeError(f"{arm_name}: expected a fresh no-checkpoint organism")
        loop = core.spiking_language_loop
        loop.ensure_tokens(sorted(core._id_to_token_raw))

        pairs = []
        for item in training_examples:
            source_ids = core.encode_text(item["prompt"])
            response_ids = core.encode_text(item["response"])
            pairs.append(TokenizedDialogPair(
                source_dataset="dolly15k_line3_paraphrase_microset",
                stimulus_ids=list(source_ids), response_ids=list(response_ids),
                quality_reward_hint=1.0, split="train"))
        for token_id in sorted({
            int(token) for pair in pairs for token in pair.response_ids
        } | {int(core.eos_token_id)}):
            core.dendritic_plateau_readout._ensure_token_col(token_id)

        watch_ids = _resolve_watch_tokens(
            core, int(pairs[0].response_ids[0]), [pair.response_ids for pair in pairs])
        for token_id in watch_ids.values():
            loop.ensure_tokens([int(token_id)])
        watched_labels = list(watch_ids)
        watched_ids = [watch_ids[label] for label in watched_labels]
        watched_cols = [loop.token_to_col[token_id] for token_id in watched_ids]
        before_columns = loop.w_projector[:, watched_cols].detach().float().clone()
        # Optional controlled comparison. The snapshot excludes trainable
        # synapse matrices and decoder weights, preserving learned weights when
        # restored while removing recurrent-state drift.
        initial_dynamic_state = None
        same_state_before = None
        if args.same_state_first_position:
            initial_dynamic_state = core.export_language_dynamic_state(
                include_synapse_matrices=False)
            same_state_before = _first_position_scores(core, watch_ids)
            core.load_language_dynamic_state(initial_dynamic_state)

        event_plan = []
        for pair_index, pair in enumerate(pairs):
            for pos, target_id in enumerate([*pair.response_ids, int(core.eos_token_id)]):
                event_plan.append({
                    "pair_index": pair_index,
                    "position": pos,
                    "target_id": int(target_id),
                    "target_surface": core.decode_token(int(target_id)),
                })
        event_cursor = 0
        event_rows = []
        mesh = core.moe_cortex.synaptic_mesh
        current_token_trace: dict[str, Any] = {}
        pending_mesh_credit: dict[str, Any] = {}
        original_components = core._language_token_components
        original_mesh_learn = mesh.learn

        if args.capture_recurrent_credit:
            def components_with_recurrent_trace(*call_args, **call_kwargs):
                nonlocal current_token_trace
                pos = call_kwargs.get("pos", call_args[2] if len(call_args) > 2 else -1)
                steps_before = int(mesh.total_steps)
                zone_trace_before = float(mesh.eligibility.detach().float().norm())
                recurrent_trace_start = mesh.recurrent_eligibility.detach().float().clone()
                recurrent_trace_before = float(recurrent_trace_start.norm())
                result = original_components(*call_args, **call_kwargs)
                steps_after = int(mesh.total_steps)
                event_frames = tuple(getattr(result[1], "zone_event_frames", ()))
                carry_fractions = []
                carry_norms = []
                for tick_index, frame in enumerate(event_frames, start=1):
                    trace = getattr(frame, "mesh_recurrent_eligibility", None)
                    if not isinstance(trace, torch.Tensor):
                        continue
                    old_trace_estimate = recurrent_trace_start * (0.85 ** tick_index)
                    carry_norm = float(old_trace_estimate.norm())
                    trace_norm = float(trace.detach().float().norm())
                    carry_norms.append(carry_norm)
                    carry_fractions.append(carry_norm / max(1e-12, trace_norm))
                current_token_trace = {
                    "position": int(pos),
                    "mesh_ticks_this_token": steps_after - steps_before,
                    "mesh_credit_frames": len(event_frames),
                    "zone_eligibility_norm_at_token_start": zone_trace_before,
                    "recurrent_eligibility_norm_at_token_start": recurrent_trace_before,
                    "zone_eligibility_norm_before_update": float(
                        mesh.eligibility.detach().float().norm()),
                    "recurrent_eligibility_norm_before_update": float(
                        mesh.recurrent_eligibility.detach().float().norm()),
                    "recurrent_prior_trace_decay_estimate": (
                        sum(0.85 ** i for i in range(1, len(carry_norms) + 1)) /
                        len(carry_norms) if carry_norms else 0.0),
                    "recurrent_prior_carry_norm_estimate": (
                        sum(carry_norms) / len(carry_norms) if carry_norms else 0.0),
                    "recurrent_prior_carry_fraction_estimate": (
                        sum(carry_fractions) / len(carry_fractions)
                        if carry_fractions else 0.0),
                }
                return result

            def mesh_learn_with_recurrent_trace(population_credit, dopamine=0.5, **learn_kwargs):
                nonlocal pending_mesh_credit
                zone_before = mesh.zone_connection_weights.detach().float().clone()
                recurrent_before = mesh.recurrent_connection_weights.detach().float().clone()
                credit = population_credit.detach().float().reshape(-1)
                update_norm = original_mesh_learn(
                    population_credit, dopamine=dopamine, **learn_kwargs)
                zone_delta = mesh.zone_connection_weights.detach().float() - zone_before
                recurrent_delta = mesh.recurrent_connection_weights.detach().float() - recurrent_before
                recurrent_traces = learn_kwargs.get("recurrent_eligibility_by_tick")
                pending_mesh_credit = {
                    **current_token_trace,
                    "population_credit_norm": float(credit.norm()),
                    "population_credit_mean": float(credit.mean()),
                    "population_credit_positive_fraction": float((credit > 0).float().mean()),
                    "population_credit_negative_fraction": float((credit < 0).float().mean()),
                    "time_resolved_update": bool(recurrent_traces is not None),
                    "mesh_credit_event_ticks": len(recurrent_traces or ()),
                    "temporal_credit_denominator": int(
                        learn_kwargs.get("temporal_credit_denominator", 0) or 0),
                    "zonal_weight_delta_norm": float(zone_delta.norm()),
                    "recurrent_weight_delta_norm": float(recurrent_delta.norm()),
                    "mesh_learn_reported_update_norm": float(update_norm),
                }
                return update_norm

            core._language_token_components = components_with_recurrent_trace
            mesh.learn = mesh_learn_with_recurrent_trace

        ledger = {label: {
            "token_id": int(watch_ids[label]),
            "surface": core.decode_token(int(watch_ids[label])),
            "positive_target_count": 0,
            "feature_aligned_delta_sum": 0.0,
            "feature_aligned_delta_on_own_target_events": 0.0,
            "column_delta_norm_sum_over_events": 0.0,
        } for label in watched_labels}
        original_learn = loop.learn

        def learn_with_column_ledger(cortical_out, target_token: int, *call_args, **call_kwargs):
            nonlocal event_cursor, pending_mesh_credit
            if event_cursor >= len(event_plan):
                raise RuntimeError("More SLL learn calls than planned response targets")
            event = event_plan[event_cursor]
            event_cursor += 1
            target_token = int(target_token)
            if target_token != event["target_id"]:
                raise RuntimeError(
                    f"Target order mismatch at event {event_cursor - 1}: "
                    f"actual {target_token}, expected {event['target_id']}")
            feature = loop.last_features.detach().float().reshape(-1).clone()
            pre = loop.w_projector[:, watched_cols].detach().float().clone()
            score_pre = torch.mv(pre.transpose(0, 1), feature.to(pre))
            result = original_learn(cortical_out, target_token, *call_args, **call_kwargs)
            post = loop.w_projector[:, watched_cols].detach().float().clone()
            delta = post - pre
            denom = max(float(torch.dot(feature, feature).item()), 1e-12)
            event_watch = {}
            for col_index, label in enumerate(watched_labels):
                signed_coeff = float(torch.dot(delta[:, col_index], feature.to(delta)).item()) / denom
                update_norm = float(delta[:, col_index].norm().item())
                is_own_target = target_token == watch_ids[label]
                watched_ledger = ledger[label]
                watched_ledger["feature_aligned_delta_sum"] += signed_coeff
                watched_ledger["column_delta_norm_sum_over_events"] += update_norm
                if is_own_target:
                    watched_ledger["positive_target_count"] += 1
                    watched_ledger["feature_aligned_delta_on_own_target_events"] += signed_coeff
                event_watch[label] = {
                    "score_before": float(score_pre[col_index]),
                    "score_after_same_feature": float(torch.dot(
                        post[:, col_index], feature.to(post)).item()),
                    "column_delta_norm": update_norm,
                    "feature_aligned_delta": signed_coeff,
                    "gold_target_event": bool(is_own_target),
                }
            event_rows.append({
                "pair_index": event["pair_index"],
                "position": event["position"],
                "gold_target_id": target_token,
                "gold_target_surface": event["target_surface"],
                "feature_norm": float(feature.norm()),
                "watched_columns": event_watch,
                "recurrent_mesh_credit": (dict(pending_mesh_credit)
                                          if args.capture_recurrent_credit else None),
            })
            pending_mesh_credit = {}
            return result

        loop.learn = learn_with_column_ledger
        training = core.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=1, training_modules=modules)
        loop.learn = original_learn
        if args.capture_recurrent_credit:
            core._language_token_components = original_components
            mesh.learn = original_mesh_learn
        if event_cursor != len(event_plan) and "spiking" in modules:
            raise RuntimeError(f"Observed {event_cursor}/{len(event_plan)} SLL learn calls")

        after_columns = loop.w_projector[:, watched_cols].detach().float().clone()
        for index, label in enumerate(watched_labels):
            vector_delta = after_columns[:, index] - before_columns[:, index]
            ledger[label]["net_column_delta_norm"] = float(vector_delta.norm())
            ledger[label]["net_column_delta_values"] = [float(value) for value in vector_delta.tolist()]
            ledger[label]["column_norm_before"] = float(before_columns[:, index].norm())
            ledger[label]["column_norm_after"] = float(after_columns[:, index].norm())
        if initial_dynamic_state is not None:
            core.load_language_dynamic_state(initial_dynamic_state)
        after_scores = _first_position_scores(core, watch_ids)
        feature_trace = None
        if args.capture_position_similarity:
            core.load_language_dynamic_state(initial_dynamic_state)
            feature_trace = _capture_teacher_forced_feature_trace(
                core, pairs[0], stage="after_learning")
        reports[arm_name] = {
            "training_modules": list(modules),
            "pairs": int(training.get("pairs", 0)),
            "tokens_trained": int(training.get("tokens_trained", 0)),
            "spiking_token_updates": int(training.get("spiking_token_updates", 0)),
            "hippocampal_episodes_trained": int(training.get("hippocampal_episodes_trained", 0)),
            "synaptic_mesh_update_norm_sum": float(training.get("synaptic_mesh_update_norm_sum", 0.0)),
            "target_exposures_in_training_data": {
                label: int(sum(int(token_id) == int(watch_ids[label])
                               for pair in pairs
                               for token_id in [*pair.response_ids, int(core.eos_token_id)]))
                for label in watched_labels
            },
            "first_position_before": baseline_scores,
            "first_position_same_state_before": same_state_before,
            "first_position_after": after_scores,
            "teacher_forced_position_feature_trace": feature_trace,
            "same_state_first_position_enabled": bool(args.same_state_first_position),
            "recurrent_credit_trace_enabled": bool(args.capture_recurrent_credit),
            "first_position_same_state_comparison": (
                {
                    "dynamic_state_restored_before_scoring": True,
                    "learned_weights_retained": True,
                    "target_rank_delta": (after_scores["target_rank"] -
                                          same_state_before["target_rank"]),
                    "nll_delta": (after_scores["first_token_nll"] -
                                  same_state_before["first_token_nll"]),
                } if same_state_before is not None else None
            ),
            "first_target_rank_delta_vs_fresh_reference": (
                after_scores["target_rank"] - baseline_scores["target_rank"]),
            "first_target_nll_delta_vs_fresh_reference": (
                after_scores["first_token_nll"] - baseline_scores["first_token_nll"]),
            "watched_column_ledger": ledger,
            "event_count": len(event_rows),
            "event_rows": event_rows,
        }
        del assistant, core, loop, pairs
        gc.collect()

    report = {
        "schema": "ziwago.mesh_contextual_v2_p3_token_column_credit.v1",
        "purpose": "per-token output-column credit audit for punctuation, EOS, first target, and factual terms",
        "checkpoint_loaded": False,
        "seed_per_arm": int(args.seed),
        "training_microset_sha256": source_hash,
        "baseline_report": str(args.baseline_report),
        "training_microset": training_examples,
        "arms": reports,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "score_note": "first-position scores are raw full-vocabulary mesh logits, not calibrated probabilities",
        "delta_note": "feature_aligned_delta estimates the exact projector-column update coefficient along that event's SLL feature vector",
        "same_state_note": (
            "controlled pre/post rank requires --same-state-first-position; "
            "without it, post score retains end-of-training dynamic state"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": report["elapsed_seconds"],
        "arms": {
            name: {
                "first_position_before": arm["first_position_before"],
                "first_position_after": arm["first_position_after"],
                "target_exposures": arm["target_exposures_in_training_data"],
                "watched_column_ledger": arm["watched_column_ledger"],
                "updates": arm["spiking_token_updates"],
                "mesh_update_norm_sum": arm["synaptic_mesh_update_norm_sum"],
            } for name, arm in reports.items()
        },
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
