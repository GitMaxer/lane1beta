"""Leakage-aware records for calibrating pre-mesh context-source reliability.

This module only builds/evaluates calibration data contracts. It does not fit a
calibrator or change inference. Source cues retain their current unit-gain path
until grouped held-out evidence can justify a reliability gate.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


PAIR_SCHEMA = "ziwago.mesh_source_reliability_pairs.v2"
SOURCE_CONDITIONS = {
    "readout": "readout_only",
    "tdr": "tdr_only",
    "episodic": "episodic_only",
    "ca3": "ca3_only",
}
FEATURE_KEYS = (
    "candidate_count", "selected_count", "top1_softmax_weight",
    "normalized_entropy", "top1_raw_gap", "selected_score_span",
)


def _row_by_position(condition: Mapping[str, Any]) -> Dict[int, Mapping[str, Any]]:
    rows = condition.get("rows", ())
    return {int(row["position"]): row for row in rows
            if isinstance(row, Mapping) and row.get("position") is not None}


def build_same_state_source_pairs(
    ablation_report: Mapping[str, Any], *,
    prompt_group_id: str,
    group_identity: str = "unverified",
) -> List[Dict[str, Any]]:
    """Create source-on vs mesh-only rows with features separated from labels.

    This legacy trajectory builder records the source's cumulative effect as a
    teacher-forced prefix evolves. Matching the initial state is insufficient
    to call each target pair same-state: source-on/off trajectories diverge
    after the first step. Only a report with an explicit target-step snapshot
    restore may produce `same_state=True`.
    """
    if not isinstance(ablation_report, Mapping):
        raise TypeError("ablation_report must be a mapping")
    state_control = str(ablation_report.get("state_control", ""))
    if "same dynamic state" not in state_control:
        raise ValueError("source pairs require a same-state ablation report")
    scope = str(ablation_report.get("intervention_scope", ""))
    target_state_matched = (
        ablation_report.get("same_target_state_before_scoring") is True
        and scope == "single_target_step_given_shared_prefix"
    )
    if not prompt_group_id:
        raise ValueError("prompt_group_id must be explicit and nonempty")
    conditions = ablation_report.get("conditions")
    if not isinstance(conditions, Mapping) or "mesh_only" not in conditions:
        raise ValueError("ablation report lacks mesh_only reference condition")
    baseline = _row_by_position(conditions["mesh_only"])
    output: List[Dict[str, Any]] = []
    for source, condition_name in SOURCE_CONDITIONS.items():
        active_condition = conditions.get(condition_name)
        if not isinstance(active_condition, Mapping):
            raise ValueError(f"ablation report lacks {condition_name}")
        active_rows = _row_by_position(active_condition)
        for position in sorted(set(baseline) & set(active_rows)):
            off = baseline[position]
            on = active_rows[position]
            if off.get("gold_token_id") != on.get("gold_token_id"):
                raise ValueError(
                    f"same-state pair changed target identity at position {position}")
            off_nll, on_nll = off.get("target_nll"), on.get("target_nll")
            off_rank, on_rank = off.get("target_rank"), on.get("target_rank")
            if None in (off_nll, on_nll, off_rank, on_rank):
                continue
            context = on.get("mesh_context") or {}
            source_diag = (context.get("source_score_diagnostics") or {}).get(source, {})
            cue_norm = float(context.get(f"{source}_norm", 0.0) or 0.0)
            features = {
                key: source_diag.get(key) for key in FEATURE_KEYS
            }
            features.update({
                "source_status": source_diag.get("status", "unknown"),
                "score_semantics": source_diag.get("score_semantics", "unknown"),
                "cue_norm": cue_norm,
                "cue_available": cue_norm > 0.0,
                "response_position": int(position),
            })
            if source == "ca3":
                features["measured_match_resonance"] = float(
                    context.get("ca3_match_resonance", 0.0) or 0.0)
                features["trace_status"] = context.get("ca3_trace_status", "unknown")
            delta_nll = float(off_nll) - float(on_nll)
            delta_rank = int(off_rank) - int(on_rank)
            output.append({
                "schema": PAIR_SCHEMA,
                "prompt_group_id": str(prompt_group_id),
                "group_identity": str(group_identity),
                "source": source,
                "position": int(position),
                "source_on_condition": condition_name,
                "source_off_condition": "mesh_only",
                "same_state": target_state_matched,
                "same_initial_state": True,
                "intervention_scope": (
                    scope if target_state_matched
                    else "source_specific_teacher_forced_trajectory"
                ),
                "pretarget_state_id": (
                    on.get("pretarget_state_id") if target_state_matched else None
                ),
                "features": features,
                "outcome": {
                    "delta_nll_off_minus_on": delta_nll,
                    "delta_rank_off_minus_on": delta_rank,
                    "source_improved_nll": delta_nll > 0.0,
                    "source_improved_rank": delta_rank > 0,
                    "nll_off": float(off_nll),
                    "nll_on": float(on_nll),
                    "rank_off": int(off_rank),
                    "rank_on": int(on_rank),
                },
            })
    return output


def build_target_step_source_pairs(
    branches: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]], *,
    prompt_group_id: str,
    group_identity: str = "unverified",
) -> List[Dict[str, Any]]:
    """Build per-target pairs after restoring one shared pretarget snapshot.

    Each ``branches[source]`` contains ``on`` and ``off`` rows. Both rows must
    report the same position, target token, and nonempty pretarget snapshot ID;
    the probe sets ``snapshot_restored=True`` only after restoring that exact
    in-memory snapshot immediately before scoring each branch.
    """
    if not prompt_group_id:
        raise ValueError("prompt_group_id must be explicit and nonempty")
    output: List[Dict[str, Any]] = []
    for source in SOURCE_CONDITIONS:
        branch = branches.get(source)
        if not isinstance(branch, Mapping):
            raise ValueError(f"missing target-step branches for {source}")
        on_by_pos = _row_by_position({"rows": branch.get("on", ())})
        off_by_pos = _row_by_position({"rows": branch.get("off", ())})
        for position in sorted(set(on_by_pos) & set(off_by_pos)):
            on, off = on_by_pos[position], off_by_pos[position]
            if on.get("gold_token_id") != off.get("gold_token_id"):
                raise ValueError(f"target identity mismatch for {source} at {position}")
            state_id = on.get("pretarget_state_id")
            if (not state_id or state_id != off.get("pretarget_state_id")
                    or on.get("snapshot_restored") is not True
                    or off.get("snapshot_restored") is not True):
                raise ValueError(f"pretarget state restore mismatch for {source} at {position}")
            on_nll, off_nll = on.get("target_nll"), off.get("target_nll")
            on_rank, off_rank = on.get("target_rank"), off.get("target_rank")
            if None in (on_nll, off_nll, on_rank, off_rank):
                continue
            context = on.get("mesh_context") or {}
            source_diag = (context.get("source_score_diagnostics") or {}).get(source, {})
            cue_norm = float(context.get(f"{source}_norm", 0.0) or 0.0)
            features = {key: source_diag.get(key) for key in FEATURE_KEYS}
            features.update({
                "source_status": source_diag.get("status", "unknown"),
                "score_semantics": source_diag.get("score_semantics", "unknown"),
                "cue_norm": cue_norm,
                "cue_available": cue_norm > 0.0,
                "response_position": int(position),
            })
            if source == "ca3":
                features["measured_match_resonance"] = float(
                    context.get("ca3_match_resonance", 0.0) or 0.0)
                features["trace_status"] = context.get("ca3_trace_status", "unknown")
            delta_nll = float(off_nll) - float(on_nll)
            delta_rank = int(off_rank) - int(on_rank)
            output.append({
                "schema": PAIR_SCHEMA,
                "prompt_group_id": str(prompt_group_id),
                "group_identity": str(group_identity),
                "source": source,
                "position": int(position),
                "source_on_condition": "all_sources",
                "source_off_condition": f"all_sources_minus_{source}",
                "same_state": True,
                "same_initial_state": True,
                "intervention_scope": "single_target_step_given_shared_prefix",
                "pretarget_state_id": str(state_id),
                "features": features,
                "outcome": {
                    "delta_nll_off_minus_on": delta_nll,
                    "delta_rank_off_minus_on": delta_rank,
                    "source_improved_nll": delta_nll > 0.0,
                    "source_improved_rank": delta_rank > 0,
                    "nll_off": float(off_nll),
                    "nll_on": float(on_nll),
                    "rank_off": int(off_rank),
                    "rank_on": int(on_rank),
                },
            })
    return output


def assess_source_reliability_fit(
    rows: Sequence[Mapping[str, Any]], *,
    fit_groups: Iterable[str] = (),
    evaluation_groups: Iterable[str] = (),
) -> Dict[str, Any]:
    """Refuse a fit when independent prompt-group validation is unavailable."""
    rows = list(rows)
    fit = {str(group) for group in fit_groups}
    evaluation = {str(group) for group in evaluation_groups}
    groups = {str(row.get("prompt_group_id")) for row in rows
              if row.get("prompt_group_id")}
    shared_reasons: List[str] = []
    if not rows:
        shared_reasons.append("no_paired_outcomes")
    if any(row.get("group_identity") != "semantic_family" for row in rows):
        shared_reasons.append("prompt_family_identity_unverified")
    if any(row.get("schema") != PAIR_SCHEMA
           or row.get("same_state") is not True
           or row.get("intervention_scope") != "single_target_step_given_shared_prefix"
           or not row.get("pretarget_state_id") for row in rows):
        shared_reasons.append("target_state_not_matched")
    if len(groups) < 2:
        shared_reasons.append("fewer_than_two_independent_prompt_groups")
    if not fit or not evaluation:
        shared_reasons.append("fit_and_evaluation_group_split_missing")
    if fit & evaluation:
        shared_reasons.append("fit_evaluation_group_overlap")
    if not (fit | evaluation).issubset(groups):
        shared_reasons.append("split_references_unknown_group")
    source_status: Dict[str, Dict[str, Any]] = {}
    for source in SOURCE_CONDITIONS:
        source_rows = [row for row in rows if row.get("source") == source]
        fit_rows = [row for row in source_rows
                    if row.get("prompt_group_id") in fit]
        eval_rows = [row for row in source_rows
                     if row.get("prompt_group_id") in evaluation]
        fit_labels = {bool(row.get("outcome", {}).get("source_improved_nll"))
                      for row in fit_rows}
        source_reasons = list(shared_reasons)
        if not fit_rows or not eval_rows:
            source_reasons.append("missing_fit_or_evaluation_rows")
        if len(fit_labels) < 2:
            source_reasons.append("fit_outcome_has_no_class_variation")
        source_status[source] = {
            "fit_ready": not source_reasons,
            "fit_rows": len(fit_rows),
            "evaluation_rows": len(eval_rows),
            "fit_prompt_groups": sorted({str(row.get("prompt_group_id"))
                                          for row in fit_rows}),
            "evaluation_prompt_groups": sorted({str(row.get("prompt_group_id"))
                                                 for row in eval_rows}),
            "fit_outcome_classes": sorted(fit_labels),
            "reasons": source_reasons,
        }
    reasons = list(shared_reasons)
    for source, result in source_status.items():
        reasons.extend(f"{source}:{reason}" for reason in result["reasons"]
                       if reason not in shared_reasons)
    return {
        "fit_ready": all(value["fit_ready"] for value in source_status.values()),
        "fit_scope": "structural split and label variation only; not a statistical power guarantee",
        "source_fit_status": source_status,
        "fitted_calibrator": False,
        "gate_active": False,
        "independent_prompt_groups": len(groups),
        "fit_groups": sorted(fit),
        "evaluation_groups": sorted(evaluation),
        "reasons": reasons,
        "reliability_target": "P(source_on_improves_target_NLL | pretarget_source_features)",
        "target_leakage_rule": "target outcomes are labels only and never cue inputs",
    }
