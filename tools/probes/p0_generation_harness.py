#!/usr/bin/env python3
"""P0 accepted-generation and identical-state channel-ablation harness.

Run checkpoint jobs through tools/limited_run.py on Windows, for example:
  python tools/limited_run.py --ram-pct 55 --cpu-pct 50 --log runs/p0_acceptance.log -- python tools/probes/p0_generation_harness.py --mode accepted --checkpoint <checkpoint> --cases <acceptance.json>

The ablation mode evaluates the same held-out prompt/reference pair from a
restored organism state for every channel mask and writes a JSON contribution
table with top-1/top-k, token NLL, EOS, shortlist coverage, and feature norms.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.evaluation.generation_acceptance import accepted_answer, classify_failure  # noqa: E402


def _load_cases(path: Path, limit: int) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("cases", raw) if isinstance(raw, dict) else raw
    cases = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        prompt = row.get("prompt", row.get("question"))
        reference = row.get("reference", row.get("response", row.get("answer", "")))
        if prompt:
            cases.append({**row, "prompt": str(prompt), "reference": str(reference)})
    return cases[:max(0, int(limit))]


def _ground(assistant, prompt: str, response: str) -> Dict[str, Any]:
    try:
        result = assistant.genesis.authority.ground(prompt, response)
        return dict(result) if isinstance(result, dict) else {"grounded": bool(result)}
    except Exception as exc:  # noqa: BLE001
        return {"grounded": False, "error": f"{type(exc).__name__}: {exc}"}


def _trace_rows_after_call(core, previous_trace, previous_length: int) -> List[Dict[str, Any]]:
    """Read traces from the list the generator left behind, including replaced lists."""
    current = getattr(core, "last_token_evidence_trace", None)
    if not isinstance(current, list):
        return []
    rows = current[previous_length:] if current is previous_trace else current
    return [row for row in rows if isinstance(row, dict)]


def _neural_generation_attempted(answer: Dict[str, Any]) -> bool:
    """Use explicit decoder route metadata; organism ticks can happen before decoding."""
    if "main_beam_entered" in answer:
        return bool(answer.get("main_beam_entered"))
    # A constrained graph/model surface can return text without entering the neural decoder.
    return str(answer.get("generation_route", "")) in {
        "beam_decoder", "postdecode_cortical_reformulation",
        "postdecode_semantic_sanitizer_clarification",
    }


def _build_generation_diagnostics(
    answer: Dict[str, Any], traces: List[Dict[str, Any]], grounding: Dict[str, Any]
) -> Dict[str, Any]:
    """Keep decoder, beam-selection, and grounding evidence together in R3 output.

    The runtime currently reports VTE scores and route labels, but does not report
    candidate token IDs/text on every route. Preserve those fields when a runtime
    supplies them and leave them explicitly null otherwise; never infer candidate
    IDs from the final response because post-decode clarification can replace it.
    """
    raw_beams = answer.get("vte_beams_evaluated", [])
    beams = [dict(row) for row in raw_beams if isinstance(row, dict)] if isinstance(raw_beams, list) else []
    selected_idx_value = answer.get("selected_beam_idx")
    try:
        selected_idx = int(selected_idx_value) if selected_idx_value is not None else None
    except (TypeError, ValueError):
        selected_idx = None
    selected_log = next((row for row in beams
                         if selected_idx is not None
                         and row.get("trajectory_idx") == selected_idx), None)
    beam_entered = bool(answer.get("main_beam_entered", False))
    selected = None
    if beam_entered or selected_log is not None:
        selected = {
            "index": selected_idx,
            "token_ids": answer.get("selected_beam_token_ids"),
            "text": (answer.get("selected_beam_text")
                     or (selected_log or {}).get("candidate_text")),
            "source": (answer.get("selected_beam_source")
                       or (selected_log or {}).get("candidate_source")
                       or (selected_log or {}).get("expert_route")),
            "scores": selected_log or {},
            "grounding": (answer.get("selected_beam_grounding")
                          if "selected_beam_grounding" in answer else
                          (selected_log or {}).get("pre_vte_grounding")),
        }
    passport = answer.get("response_passport", {})
    passport = dict(passport) if isinstance(passport, dict) else {}
    return {
        "selected_beam": selected,
        "selected_beam_fields_available": {
            "token_ids": bool(selected and selected.get("token_ids") is not None),
            "text": bool(selected and selected.get("text")),
            "source": bool(selected and selected.get("source")),
            "scores": bool(selected and selected.get("scores")),
            "grounding": bool(selected and selected.get("grounding") is not None),
        },
        "beam_candidates": beams,
        "decoder_step_trace": traces,
        "final_response_text": answer.get("pure_weight_generated_response", ""),
        "pre_sanitizer_draft": answer.get("pre_sanitizer_draft"),
        "response_passport": passport,
        "assistant_grounding": passport.get("grounding"),
        "acceptance_grounding": grounding,
    }


def _weighted_channel_mean(rows: List[Dict[str, Any]], channel: str, metric: str):
    weighted_sum = 0.0
    total_steps = 0
    for row in rows:
        stats = (row.get("channel_logit_telemetry", {}) or {}).get(channel, {})
        steps = int(stats.get("steps", 0)) if isinstance(stats, dict) else 0
        value = stats.get(metric) if isinstance(stats, dict) else None
        if steps > 0 and isinstance(value, (int, float)) and math.isfinite(float(value)):
            weighted_sum += float(value) * steps
            total_steps += steps
    return weighted_sum / total_steps if total_steps else None


def probe_fast_path_activity(core, cases: List[Dict[str, Any]], tokens_per_case: int = 4) -> Dict[str, Any]:
    """Exercise the real one-tick IntegratedOrganism path before free-run."""
    import torch.nn.functional as F

    samples = []
    column_stats = []
    with core.evaluation_context():
        for case_index, case in enumerate(cases):
            prompt_ids = core.encode_text(case["prompt"])
            if not prompt_ids:
                continue
            q_raw = core.compute_stimulus_vec64(prompt_ids)
            q_vec, _, _ = core._prepare_language_query(
                case["prompt"], q_raw, use_ngrams=core.use_ngrams)
            tested = prompt_ids[:max(1, int(tokens_per_case))]
            spike_tokens = feature_tokens = 0
            raw_spike_norms, raw_l5_norms, feature_norms = [], [], []
            for token in tested:
                token_vec = core.get_vec64(int(token))
                x = F.normalize(q_vec + token_vec, dim=0)
                concept = core.decode_token(int(token)).strip()
                _, out = core.spiking_language_loop.step(
                    x, [core.eos_token_id], learn=False,
                    cortical_step=lambda value, label=concept: core.life.present_fast(
                        core, value, concepts=[label] if label else []))
                spike_tokens += int(float(out.combined_spikes.detach().float().sum()) > 0.0)
                feature_tokens += int(float(core.spiking_language_loop.last_feature_norm) > 0.0)
                raw_spike_norms.append(float(core.spiking_language_loop.last_raw_spike_norm))
                raw_l5_norms.append(float(core.spiking_language_loop.last_raw_l5_norm))
                feature_norms.append(float(core.spiking_language_loop.last_feature_norm))
                for column_id in out.active_expert_ids:
                    column = core.moe_cortex.columns[column_id]
                    stats = dict(getattr(column, "last_phase1_stats", {}))
                    column_stats.append({"case_index": case_index, "token": int(token),
                                         "column": int(column_id), **stats})
            samples.append({"case_index": case_index, "tokens": len(tested),
                            "tokens_with_spikes": spike_tokens,
                            "tokens_with_features": feature_tokens,
                            "spike_fraction": spike_tokens / max(1, len(tested)),
                            "feature_fraction": feature_tokens / max(1, len(tested)),
                            "raw_spike_norm_mean": sum(raw_spike_norms) / max(1, len(raw_spike_norms)),
                            "raw_l5_norm_mean": sum(raw_l5_norms) / max(1, len(raw_l5_norms)),
                            "projector_norm_mean": sum(feature_norms) / max(1, len(feature_norms))})
    tokens = sum(row["tokens"] for row in samples)
    spike_tokens = sum(row["tokens_with_spikes"] for row in samples)
    feature_tokens = sum(row["tokens_with_features"] for row in samples)
    return {"path": "IntegratedOrganism.present_fast -> SparselyGatedCorticalMoE -> SpikingLanguageLoop",
            "cases": len(samples), "tokens": tokens, "tokens_with_spikes": spike_tokens,
            "spike_fraction": spike_tokens / max(1, tokens),
            "target_80_percent_met": spike_tokens / max(1, tokens) >= 0.80,
            "tokens_with_nonzero_projector_features": feature_tokens,
            "projector_feature_fraction": feature_tokens / max(1, tokens),
            "active_column_steps": column_stats,
            "samples": samples}


def run_accepted(assistant, cases: List[Dict[str, Any]], max_tokens: int) -> Dict[str, Any]:
    core = assistant.organism
    records = []
    classified = 0
    accepted = 0
    for index, case in enumerate(cases):
        error = ""
        answer: Dict[str, Any] = {}
        with core.evaluation_context():
            loop = core.spiking_language_loop
            steps_before = int(getattr(loop, "total_steps", 0))
            spikes_before = int(getattr(loop, "neural_spike_tokens", 0))
            features_before = int(getattr(loop, "nonzero_feature_tokens", 0))
            evidence_trace = getattr(core, "last_token_evidence_trace", [])
            trace_before = len(evidence_trace) if isinstance(evidence_trace, list) else 0
            try:
                answer = assistant.chat(case["prompt"], max_tokens=max_tokens)
                answer = dict(answer or {})
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            response = str(answer.get("pure_weight_generated_response", ""))
            grounding = _ground(assistant, case["prompt"], response)
            grounded = bool(grounding.get("grounded", False))
            learned_eos = bool(answer.get("stopped_by_learned_eos", False))
            tdr = getattr(core, "_last_tdr_report", None)
            tdr = dict(tdr) if isinstance(tdr, dict) else {}
            ledger = getattr(core, "last_chemistry_actuation", {}).get("evidence_ledger", {})
            telemetry = core.spiking_language_loop.activity_telemetry()
            steps_delta = max(0, int(getattr(loop, "total_steps", 0)) - steps_before)
            spikes_delta = max(0, int(getattr(loop, "neural_spike_tokens", 0)) - spikes_before)
            features_delta = max(0, int(getattr(loop, "nonzero_feature_tokens", 0)) - features_before)
            traces = _trace_rows_after_call(core, evidence_trace, trace_before)
            fast_traces = [row for row in traces if isinstance(row, dict) and not row.get("full_dwell")]
            fast_spikes = sum(float(row.get("spike_count", 0.0)) > 0.0 for row in fast_traces)
            telemetry["response_token_steps"] = steps_delta
            telemetry["response_tokens_with_spikes"] = spikes_delta
            telemetry["response_tokens_with_features"] = features_delta
            telemetry["response_spike_fraction"] = spikes_delta / max(1, steps_delta)
            telemetry["response_feature_fraction"] = features_delta / max(1, steps_delta)
            telemetry["fast_path_tokens"] = len(fast_traces)
            telemetry["fast_path_tokens_with_spikes"] = fast_spikes
            telemetry["fast_path_spike_fraction"] = fast_spikes / max(1, len(fast_traces))
            channels = ledger.get("channels", {}) if isinstance(ledger, dict) else {}
            trace_conflict_steps = sum(
                sum(bool(info.get("changed_winner")) for info in
                    (row.get("channels", {}) or {}).values() if isinstance(info, dict)) >= 2
                for row in traces if isinstance(row, dict))
            conflict = bool(getattr(core, "_language_abstain_requested", False)) or trace_conflict_steps > 0
            trace_empty_steps = sum(
                int(row.get("candidates", 0)) == 0 for row in traces if isinstance(row, dict))
            action_deferred = bool(answer.get("organism_deferred", False))
            generation_route = str(answer.get("generation_route", ""))
            decision = answer.get("organism_decision", {})
            gate_bypassed = bool(answer.get("generation_gate_bypassed"))
            if isinstance(decision, dict) and decision and not gate_bypassed:
                action_deferred = action_deferred or not bool(decision.get("committed", True))
            generation_attempted = _neural_generation_attempted(answer)
            zero_features = generation_attempted and steps_delta > 0 and features_delta == 0
            is_accepted = accepted_answer(case, response, grounded)
            failures = classify_failure(
                accepted=is_accepted, exception=error or str(answer.get("chat_exception", "")),
                empty_shortlist=(trace_empty_steps > 0 or tdr.get("mode") == "empty" or
                                 ("selected_candidates" in tdr and int(tdr["selected_candidates"]) == 0)),
                eos_stopped=learned_eos, zero_features=zero_features,
                channel_conflict=conflict, grounded=grounded,
                generation_attempted=generation_attempted,
                action_deferred=action_deferred,
                grounding_enforced=bool(
                    (answer.get("generation_verification") or {}).get("enforced", False)),
                generation_route=generation_route,
                generation_kind=str(answer.get("generation_kind", "")))
            record = {
                "index": index, "prompt": case["prompt"], "reference": case["reference"],
                "family_id": case.get("family_id"), "split": case.get("split"),
                "provenance": case.get("provenance"),
                "answer": response, "accepted": is_accepted, "failure_classes": failures,
                "classified": bool(is_accepted or failures), "grounding": grounding,
                "generation_attempted": generation_attempted,
                "organism_deferred": action_deferred,
                "organism_decision": decision if isinstance(decision, dict) else {},
                "generation_kind": answer.get("generation_kind"),
                "generation_route": generation_route or None,
                "ca3_top1_resonance": answer.get("ca3_top1_resonance"),
                "epistemic_uncertainty": answer.get("epistemic_uncertainty"),
                "active_inference_clarification_triggered": answer.get(
                    "active_inference_clarification_triggered"),
                "endogenous_cortical_think_triggered": answer.get(
                    "endogenous_cortical_think_triggered"),
                "main_beam_entered": answer.get("main_beam_entered"),
                "main_beam_tokens": answer.get("main_beam_tokens"),
                "finish_reason": answer.get("finish_reason"),
                "stopped_by_learned_eos": learned_eos,
                "tdr": tdr, "feature_telemetry": telemetry,
                "pre_sanitizer_draft": answer.get("pre_sanitizer_draft"),
                "response_passport": answer.get("response_passport", {}),
                "generation_diagnostics": _build_generation_diagnostics(
                    answer, traces, grounding),
                "failure_evidence": {"empty_shortlist_steps": trace_empty_steps,
                                     "channel_conflict_steps": trace_conflict_steps,
                                     "organism_spiking_loop_steps": steps_delta,
                                     "main_beam_tokens": int(answer.get("main_beam_tokens", 0) or 0),
                                     "fast_path_spike_fraction": telemetry["fast_path_spike_fraction"],
                                     "evidence_trace_rows": len(traces)},
                "evidence_channels": channels,
                "exception": error or answer.get("chat_exception"),
            }
        accepted += int(is_accepted)
        classified += int(record["classified"])
        records.append(record)
        print(json.dumps({"stage": "case", "index": index, "accepted": is_accepted,
                          "failure_classes": failures, "answer": response[:180]},
                         ensure_ascii=False), flush=True)
    family_summary: Dict[str, Dict[str, Any]] = {}
    for row in records:
        family = str(row.get("family_id") or "unspecified")
        stats = family_summary.setdefault(family, {
            "cases": 0, "accepted": 0, "failure_class_counts": {}})
        stats["cases"] += 1
        stats["accepted"] += int(bool(row["accepted"]))
        for cause in row["failure_classes"]:
            counts = stats["failure_class_counts"]
            counts[cause] = counts.get(cause, 0) + 1
    summary = {"mode": "accepted", "cases": len(records), "accepted": accepted,
               "classified_failures": sum(bool(row["failure_classes"]) for row in records),
               "classification_coverage": classified / max(1, len(records)),
               "failure_class_counts": {
                   name: sum(name in row["failure_classes"] for row in records)
                   for name in sorted({cause for row in records
                                       for cause in row["failure_classes"]})},
               "family_summary": family_summary,
               "acceptance_gate_passed": bool(len(records) >= 20 and accepted >= 1
                                               and classified == len(records)),
               "max_tokens": int(max_tokens), "records": records}
    return summary


ABLATIONS = {
    "baseline": {},
    "readout_core_off": {"readout_core": True},
    "readout_swr_off": {"readout_swr": True},
    "readout_bank_off": {"readout_bank": True},
    "spiking_off": {"spiking": True},
    "pc_off": {"pc": True},
    "hippo_pool_off": {"hippo_pool": True},
    "ba44_off": {"ba44": True},
    "chemistry_off": {"chemistry": True},
}


def run_ablations(core, cases: List[Dict[str, Any]], top_k: int,
                  limit: int = 20) -> Dict[str, Any]:
    rows = []
    eligible = []
    excluded = []
    ro = core.dendritic_plateau_readout
    for case_index, case in enumerate(cases):
        targets = core.encode_text(case["reference"])
        reason = None
        if not targets:
            reason = "empty_reference"
        elif len(targets) >= int(ro.max_pos):
            reason = "reference_reaches_positional_limit"
        elif any(token not in ro.tok_to_col for token in targets):
            reason = "reference_contains_oov_token"
        elif core.eos_token_id not in ro.tok_to_col:
            reason = "eos_not_in_learned_vocabulary"
        if reason:
            excluded.append({"case_index": case_index, "reason": reason})
        else:
            eligible.append((case_index, case))
    eligible = eligible[:max(0, int(limit))]
    for case_index, case in eligible:
        for name, mask in ABLATIONS.items():
            result = core.teacher_forced_likelihood(
                case["prompt"], case["reference"], ablation=mask,
                top_k=top_k, use_tdr=True)
            rows.append({**result, "case_index": case_index, "condition": name,
                         "ablation": name, "ablation_mask": dict(mask),
                         "prompt": case["prompt"], "reference": case["reference"]})
            print(json.dumps({"stage": "ablation", "case": case_index,
                              "name": name, "available": result.get("available"),
                              "mean_nll": result.get("mean_nll"),
                              "top1": result.get("top1_accuracy"),
                              "topk": result.get("top_k_accuracy"),
                              "eos": result.get("termination", {}).get("correct"),
                              "candidate_misses": result.get("candidate_misses"),
                              "pool_c_candidates": result.get("pool_c_candidate_count"),
                              "pool_c_argmax_changes": result.get("pool_c_argmax_changes")},
                             ensure_ascii=False), flush=True)
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if row.get("available"):
            grouped.setdefault(str(row["ablation"]), []).append(row)
    # Store every scenario even if some cases were unavailable due to OOV.
    table = {}
    for name in ABLATIONS:
        subset = [row for row in rows if row["ablation"] == name and row.get("available")]
        tokens = sum(int(row.get("token_count", 0)) for row in subset)
        scored_tokens = sum(int(row.get("scored_token_count", row.get("token_count", 0)))
                            for row in subset)
        table[name] = {
            "cases_available": len(subset), "token_count": tokens,
            "scored_token_count": scored_tokens,
            "eventless_token_count": sum(int(row.get("eventless_token_count", 0))
                                          for row in subset),
            "event_coverage": scored_tokens / tokens if tokens else None,
            "mean_nll": (sum(float(row["nll_sum"]) for row in subset) / scored_tokens
                         if scored_tokens else None),
            "top1_accuracy": (
                sum(int(row.get("scored_token_count", row.get("token_count", 0)))
                    * float(row["top1_accuracy"] or 0.0) for row in subset
                    if row.get("top1_accuracy") is not None) / scored_tokens
                if scored_tokens else None),
            "top_k_accuracy": (
                sum(int(row.get("scored_token_count", row.get("token_count", 0)))
                    * float(row["top_k_accuracy"] or 0.0) for row in subset
                    if row.get("top_k_accuracy") is not None) / scored_tokens
                if scored_tokens else None),
            "eos_scored_cases": sum(bool(row.get("termination", {}).get(
                "decision_available", row.get("termination", {}).get("available")))
                                     for row in subset),
            "eos_eventless_cases": sum(bool(row.get("termination", {}).get("available"))
                                        and not bool(row.get("termination", {}).get(
                                            "decision_available", row.get("termination", {}).get(
                                                "available"))) for row in subset),
            "eos_accuracy": (
                sum(row.get("termination", {}).get("correct") is True for row in subset)
                / sum(bool(row.get("termination", {}).get(
                    "decision_available", row.get("termination", {}).get("available")))
                      for row in subset)
                if any(bool(row.get("termination", {}).get(
                    "decision_available", row.get("termination", {}).get("available")))
                       for row in subset) else None),
            "candidate_misses": sum(int(row.get("candidate_misses", 0)) for row in subset),
            "pool_c_argmax_changes": sum(int(row.get("pool_c_argmax_changes", 0)) for row in subset),
            "pool_c_active_steps": sum(int(row.get("pool_c_active_steps", 0)) for row in subset),
            "pool_c_candidate_count": sum(int(row.get("pool_c_candidate_count", 0))
                                          for row in subset),
            "pool_c_selected_count": sum(int(row.get("pool_c_selected_count", 0))
                                         for row in subset),
            "pool_c_argmax_change_rate": (sum(int(row.get("pool_c_argmax_changes", 0))
                                               for row in subset) / scored_tokens
                                       if scored_tokens else None),
            "feature_norms": {
                "spike_mean": (sum(float(row.get("feature_norms", {}).get("spike_mean", 0.0))
                                    * int(row.get("token_count", 0)) for row in subset) / tokens
                               if tokens else None),
                "l5_mean": (sum(float(row.get("feature_norms", {}).get("l5_mean", 0.0))
                                * int(row.get("token_count", 0)) for row in subset) / tokens
                            if tokens else None),
                "projector_mean": (sum(float(row.get("feature_norms", {}).get("projector_mean", 0.0))
                                        * int(row.get("token_count", 0)) for row in subset) / tokens
                                   if tokens else None),
            },
            "channel_logit_telemetry": {
                channel: {
                    "steps": sum(int(row.get("channel_logit_telemetry", {}).get(channel, {}).get(
                        "steps", 0)) for row in subset),
                    "mean_l2_norm": _weighted_channel_mean(subset, channel, "mean_l2_norm"),
                    "mean_logit_range": _weighted_channel_mean(subset, channel, "mean_logit_range"),
                    "leave_one_channel_out_winner_change_rate": _weighted_channel_mean(
                        subset, channel, "leave_one_channel_out_winner_change_rate"),
                }
                for channel in sorted({name for row in subset
                                       for name in (row.get("channel_logit_telemetry", {}) or {})})
            },
        }
    baseline = table.get("baseline", {})
    baseline_rows = {int(row["case_index"]): row for row in rows
                     if row.get("available") and row.get("ablation") == "baseline"}
    channel_effects = {}
    for condition in ABLATIONS:
        if condition == "baseline":
            continue
        condition_rows = {int(row["case_index"]): row for row in rows
                          if row.get("available") and row.get("ablation") == condition}
        paired = [(baseline_rows[index], condition_rows[index])
                  for index in sorted(set(baseline_rows) & set(condition_rows))]
        paired_eventful_rows = []
        for base, masked in paired:
            def eventful_by_position(row):
                trace = row.get("token_rank_trace", [])
                if not isinstance(trace, list):
                    return {}
                return {int(item["position"]): item for item in trace
                        if isinstance(item, dict) and item.get("mesh_event_available")
                        and isinstance(item.get("target_nll"), (int, float))}
            base_positions = eventful_by_position(base)
            masked_positions = eventful_by_position(masked)
            for position in sorted(set(base_positions) & set(masked_positions)):
                paired_eventful_rows.append((base_positions[position], masked_positions[position]))
        paired_tokens = len(paired_eventful_rows)
        nll_delta_sum = sum(float(masked_step["target_nll"])
                            - float(base_step["target_nll"])
                            for base_step, masked_step in paired_eventful_rows)
        top1_delta = sum(int(bool(masked_step.get("correct_top1")))
                         - int(bool(base_step.get("correct_top1")))
                         for base_step, masked_step in paired_eventful_rows)
        topk_delta = sum(int(bool(masked_step.get("correct_top_k")))
                         - int(bool(base_step.get("correct_top_k")))
                         for base_step, masked_step in paired_eventful_rows)
        paired_metric_source = "common_eventful_positions"
        if not any("token_rank_trace" in row for pair in paired for row in pair):
            # Compatibility for stored reports predating event-level traces;
            # new measurements always use the common eventful positions above.
            paired_metric_source = "legacy_case_aggregate"
            paired_tokens = sum(min(
                int(base.get("scored_token_count", base.get("token_count", 0))),
                int(masked.get("scored_token_count", masked.get("token_count", 0))))
                for base, masked in paired)
            nll_delta_sum = sum(float(masked.get("nll_sum", 0.0))
                                - float(base.get("nll_sum", 0.0))
                                for base, masked in paired)
            top1_delta = sum((float(masked.get("top1_accuracy") or 0.0)
                              - float(base.get("top1_accuracy") or 0.0))
                             * min(int(base.get("scored_token_count", base.get("token_count", 0))),
                                   int(masked.get("scored_token_count", masked.get("token_count", 0))))
                             for base, masked in paired)
            topk_delta = sum((float(masked.get("top_k_accuracy") or 0.0)
                              - float(base.get("top_k_accuracy") or 0.0))
                             * min(int(base.get("scored_token_count", base.get("token_count", 0))),
                                   int(masked.get("scored_token_count", masked.get("token_count", 0))))
                             for base, masked in paired)
        changed_positions = compared_positions = 0
        for base, masked in paired:
            left = base.get("predicted_token_ids")
            right = masked.get("predicted_token_ids")
            if not isinstance(left, list) or not isinstance(right, list):
                continue
            for a, b in zip(left, right):
                if a is None or b is None:
                    continue
                compared_positions += 1
                changed_positions += int(a != b)
        channel_effects[condition] = {
            "paired_cases": len(paired),
            "paired_tokens": paired_tokens,
            "paired_metric_source": paired_metric_source,
            "nll_delta_off_minus_baseline_per_token": (
                nll_delta_sum / paired_tokens if paired_tokens else None),
            "top1_delta_off_minus_baseline": top1_delta / paired_tokens if paired_tokens else None,
            "top_k_delta_off_minus_baseline": topk_delta / paired_tokens if paired_tokens else None,
            "argmax_changed_fraction": (changed_positions / compared_positions
                                         if compared_positions else None),
            "argmax_compared_positions": compared_positions,
            "interpretation": (
                "Positive NLL delta means removing this route worsened likelihood; "
                "negative accuracy delta means removal lowered accuracy."),
        }
    pool_off = table.get("hippo_pool_off", {})
    pool_c_comparable = bool(baseline.get("cases_available", 0)
                             and pool_off.get("cases_available", 0))
    pool_c_effect = {
        "available": pool_c_comparable,
        "nll_on": baseline.get("mean_nll"), "nll_off": pool_off.get("mean_nll"),
        "nll_not_worse": (baseline.get("mean_nll", math.inf)
                          <= pool_off.get("mean_nll", math.inf)) if pool_c_comparable else None,
        "argmax_change_rate_on": baseline.get("pool_c_argmax_change_rate", 0.0),
        "argmax_change_rate_at_least_1_percent": (
            float(baseline.get("pool_c_argmax_change_rate", 0.0)) >= 0.01
            if pool_c_comparable else None),
        "top1_not_degraded": (baseline.get("top1_accuracy", 0.0)
                              >= pool_off.get("top1_accuracy", 0.0)) if pool_c_comparable else None,
        "top_k_not_degraded": (baseline.get("top_k_accuracy", 0.0)
                               >= pool_off.get("top_k_accuracy", 0.0)) if pool_c_comparable else None,
        "eos_not_degraded": (baseline.get("eos_accuracy", 0.0)
                             >= pool_off.get("eos_accuracy", 0.0)) if pool_c_comparable else None,
    }
    pool_c_effect["metric_passed"] = (all((pool_c_effect["nll_not_worse"],
                                           pool_c_effect["argmax_change_rate_at_least_1_percent"],
                                           pool_c_effect["top1_not_degraded"],
                                           pool_c_effect["top_k_not_degraded"],
                                           pool_c_effect["eos_not_degraded"]))
                                      if pool_c_comparable else None)
    exclusion_counts: Dict[str, int] = {}
    for row in excluded:
        exclusion_counts[row["reason"]] = exclusion_counts.get(row["reason"], 0) + 1
    return {"mode": "ablation", "cases": len(eligible),
            "input_cases": len(cases), "compatible_cases_found": len(eligible),
            "excluded_cases": len(excluded),
            "exclusion_reasons": exclusion_counts, "excluded": excluded,
            "top_k": int(top_k),
            "channels": list(ABLATIONS), "table": table,
            "channel_effects": channel_effects,
            "effect_method": "paired leave-one-channel-out vs baseline on the same restored state and cases",
            "identifiability": {
                "status": "conditional_single_channel_ablation",
                "limitations": [
                    "Effects are conditional on the intact model and are not additive.",
                    "Interactions between channels and shared upstream state are not separated.",
                    "Unmatched or unavailable cases are excluded from paired deltas.",
                ],
            },
            "pool_c_metric": pool_c_effect, "records": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("accepted", "ablation", "fast"), default="accepted")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--short-reference-first", action="store_true",
                        help="Select a diagnostic 20-case slice by shortest reference, preserving source order on ties.")
    parser.add_argument("--runtime-version", type=int, default=20)
    parser.add_argument("--decision-budget-ms", type=int, default=None,
                        help="Temporary measured override for the organism action-decision clock.")
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    import torch
    torch.set_num_threads(6)
    from ziwago_assistant import ZiwagoBiologicalSNNAssistant

    cases = _load_cases(args.cases, args.limit)
    if args.short_reference_first:
        raw = json.loads(args.cases.read_text(encoding="utf-8"))
        rows = raw.get("cases", raw) if isinstance(raw, dict) else raw
        cases = [dict(row, prompt=str(row.get("prompt", row.get("question", ""))),
                      reference=str(row.get("reference", row.get("response", row.get("answer", "")))))
                 for row in rows if isinstance(row, dict) and row.get("prompt", row.get("question"))]
        cases.sort(key=lambda row: (len(row.get("reference", "")),
                                   str(row.get("family_id", "")), row["prompt"]))
        if args.mode != "ablation":
            cases = cases[:max(0, args.limit)]
    if not cases:
        raise SystemExit("No usable acceptance cases found.")
    print(json.dumps({"stage": "start", "mode": args.mode, "cases": len(cases),
                      "selection": "shortest_reference" if args.short_reference_first else "source_order",
                      "checkpoint": str(args.checkpoint), "dataset": str(args.cases)},
                     ensure_ascii=False), flush=True)
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(
        root=ROOT, checkpoint_path=args.checkpoint, workers=1, cpu_threads=6,
        seed=20261120, runtime_version=args.runtime_version)
    core = assistant.organism
    if args.decision_budget_ms is not None:
        if args.decision_budget_ms < 1:
            raise SystemExit("--decision-budget-ms must be positive")
        if not hasattr(core, "life"):
            raise SystemExit("The checkpoint has no integrated organism action clock")
        core.life.cfg.decision_budget_ms = int(args.decision_budget_ms)
    fast_path_cases = cases[:max(0, args.limit)] if args.mode == "ablation" else cases
    fast_path_activity = probe_fast_path_activity(core, fast_path_cases)
    activity_log = {key: value for key, value in fast_path_activity.items()
                    if key != "active_column_steps"}
    print(json.dumps({"stage": "fast_path_activity", **activity_log},
                     ensure_ascii=False), flush=True)
    if args.mode == "fast":
        result = {"mode": "fast", "cases": len(cases),
                  "fast_path_activity": fast_path_activity}
    elif args.mode == "accepted":
        max_tokens = args.max_tokens or int(core.dendritic_plateau_readout.max_pos)
        result = run_accepted(assistant, cases, max_tokens)
    else:
        result = run_ablations(core, cases, args.top_k, limit=args.limit)
    result.update({"checkpoint": str(args.checkpoint), "dataset": str(args.cases),
                   "selection": "shortest_reference" if args.short_reference_first else "source_order",
                   "decision_budget_ms": int(core.life.cfg.decision_budget_ms)
                   if hasattr(core, "life") else None,
                   "restore_migrations": dict(getattr(core, "restore_migrations", {})),
                   "fast_path_activity": fast_path_activity,
                   "runtime_version": args.runtime_version,
                   "elapsed_seconds": round(time.perf_counter() - started, 2),
                   "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    output = args.output or ROOT / "runs" / f"p0_{args.mode}_latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "summary", "mode": args.mode,
                      "output": str(output), "cases": result["cases"],
                      "accepted": result.get("accepted"),
                      "classification_coverage": result.get("classification_coverage"),
                      "acceptance_gate_passed": result.get("acceptance_gate_passed"),
                      "elapsed_seconds": result["elapsed_seconds"]},
                     ensure_ascii=False), flush=True)
    return 0 if args.mode in ("ablation", "fast") or result.get("acceptance_gate_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
