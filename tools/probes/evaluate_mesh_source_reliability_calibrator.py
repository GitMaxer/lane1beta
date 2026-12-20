#!/usr/bin/env python3
"""Evaluate leakage-safe source reliability models on held-out prompt families.

This is an offline diagnostic. It never writes a fitted gate into the organism.
Features are restricted to the pretarget diagnostics in each paired row; paired
NLL outcomes are labels only. Families receive equal total weight so long
answers do not dominate the family-level validation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


FEATURES = (
    "candidate_count",
    "selected_count",
    "top1_softmax_weight",
    "normalized_entropy",
    "top1_raw_gap",
    "selected_score_span",
    "cue_norm",
    "cue_available",
    "response_position",
)
L2_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
SOURCES = ("readout", "tdr", "episodic", "ca3")
PAIR_SCHEMA = "ziwago.mesh_source_reliability_pairs.v2"


def _read_rows(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = report.get("source_reliability_pairs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Input report has no source_reliability_pairs")
    invalid = [row for row in rows if (
        row.get("schema") != PAIR_SCHEMA
        or row.get("same_state") is not True
        or row.get("intervention_scope") != "single_target_step_given_shared_prefix"
        or not row.get("pretarget_state_id")
    )]
    if invalid:
        raise ValueError(
            "Refusing per-step calibration: input contains trajectory-level or "
            "unverified target-state pairs")
    return report, rows


def _family_weights(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    counts: dict[str, int] = {}
    for row in rows:
        group = str(row.get("prompt_group_id") or "")
        if not group:
            raise ValueError("Every row must have a prompt_group_id")
        counts[group] = counts.get(group, 0) + 1
    return np.asarray([1.0 / counts[str(row["prompt_group_id"])] for row in rows],
                      dtype=np.float64)


def _matrix(rows: Sequence[dict[str, Any]], fill: np.ndarray | None = None):
    values = np.full((len(rows), len(FEATURES)), np.nan, dtype=np.float64)
    for row_index, row in enumerate(rows):
        features = row.get("features") or {}
        for col, key in enumerate(FEATURES):
            value = features.get(key)
            if isinstance(value, bool):
                values[row_index, col] = float(value)
            elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                values[row_index, col] = float(value)
    if fill is None:
        fill = np.asarray([
            float(np.nanmedian(values[:, col]))
            if np.isfinite(values[:, col]).any() else 0.0
            for col in range(values.shape[1])
        ], dtype=np.float64)
    for col in range(values.shape[1]):
        values[~np.isfinite(values[:, col]), col] = fill[col]
    return values, fill


def _fit_transform(train_x: np.ndarray, train_w: np.ndarray):
    denominator = max(float(train_w.sum()), 1e-12)
    mean = (train_x * train_w[:, None]).sum(axis=0) / denominator
    variance = (((train_x - mean) ** 2) * train_w[:, None]).sum(axis=0) / denominator
    scale = np.sqrt(variance)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def _fit_logistic(x: np.ndarray, y: np.ndarray, weights: np.ndarray,
                  l2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fill = np.asarray([
        float(np.nanmedian(x[:, col])) if np.isfinite(x[:, col]).any() else 0.0
        for col in range(x.shape[1])
    ])
    x, _ = _matrix_from_array(x, fill)
    mean, scale = _fit_transform(x, weights)
    z = (x - mean) / scale
    design = np.column_stack((z, np.ones(len(z))))
    beta = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.full(design.shape[1], float(l2), dtype=np.float64)
    penalty[-1] = 0.0
    for _ in range(100):
        p = _sigmoid(design @ beta)
        grad = design.T @ (weights * (y - p)) - penalty * beta
        curvature = weights * p * (1.0 - p)
        hessian = design.T @ (curvature[:, None] * design) + np.diag(penalty)
        try:
            step = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return beta, mean, scale


def _matrix_from_array(x: np.ndarray, fill: np.ndarray):
    x = x.copy()
    for col in range(x.shape[1]):
        x[~np.isfinite(x[:, col]), col] = fill[col]
    return x, fill


def _sigmoid(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-value))


def _predict(rows: Sequence[dict[str, Any]], beta: np.ndarray,
             mean: np.ndarray, scale: np.ndarray, fill: np.ndarray) -> np.ndarray:
    # Impute missing eval features using fit-only medians; never summarize the
    # held-out feature distribution while producing predictions.
    x, _ = _matrix(rows, fill)
    z = (x - mean) / scale
    return _sigmoid(np.column_stack((z, np.ones(len(z)))) @ beta)


def _metrics(rows: Sequence[dict[str, Any]], probabilities: np.ndarray) -> dict[str, Any]:
    y = np.asarray([bool(row["outcome"]["source_improved_nll"]) for row in rows],
                   dtype=np.float64)
    weights = _family_weights(rows)
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    losses = -(y * np.log(probabilities) + (1.0 - y) * np.log1p(-probabilities))
    brier = (probabilities - y) ** 2
    family_metrics = {}
    for group in sorted({str(row["prompt_group_id"]) for row in rows}):
        indices = np.asarray([i for i, row in enumerate(rows)
                              if str(row["prompt_group_id"]) == group])
        family_metrics[group] = {
            "rows": int(len(indices)),
            "observed_improvement_rate": float(y[indices].mean()),
            "brier": float(brier[indices].mean()),
            "log_loss": float(losses[indices].mean()),
            "mean_predicted_probability": float(probabilities[indices].mean()),
        }
    return {
        "family_balanced_brier": float(np.average(brier, weights=weights)),
        "family_balanced_log_loss": float(np.average(losses, weights=weights)),
        "row_weighted_brier": float(brier.mean()),
        "row_weighted_log_loss": float(losses.mean()),
        "observed_improvement_rate_family_balanced": float(np.average(y, weights=weights)),
        "mean_predicted_probability_family_balanced": float(
            np.average(probabilities, weights=weights)),
        "families": family_metrics,
    }


def _group_rows(rows: Sequence[dict[str, Any]], groups: set[str]):
    return [row for row in rows if str(row["prompt_group_id"]) in groups]


def _fit_source(rows: list[dict[str, Any]], fit_groups: set[str],
                eval_groups: set[str]) -> dict[str, Any]:
    source_fit = _group_rows(rows, fit_groups)
    source_eval = _group_rows(rows, eval_groups)
    y_fit = np.asarray([bool(r["outcome"]["source_improved_nll"])
                        for r in source_fit], dtype=np.float64)
    if not source_fit or not source_eval or len(np.unique(y_fit)) < 2:
        return {"fit_status": "not_fit", "fit_rows": len(source_fit),
                "evaluation_rows": len(source_eval),
                "reason": "missing_rows_or_fit_outcome_class_variation"}

    x_fit, fill = _matrix(source_fit)
    fit_weights = _family_weights(source_fit)
    fit_group_names = sorted({str(r["prompt_group_id"]) for r in source_fit})
    cv_scores = []
    for l2 in L2_GRID:
        family_briers = []
        for held_group in fit_group_names:
            fold_train = [r for r in source_fit if str(r["prompt_group_id"]) != held_group]
            fold_valid = [r for r in source_fit if str(r["prompt_group_id"]) == held_group]
            y_train = np.asarray([bool(r["outcome"]["source_improved_nll"])
                                  for r in fold_train], dtype=np.float64)
            if not fold_train or len(np.unique(y_train)) < 2:
                continue
            x_train, fold_fill = _matrix(fold_train)
            model, mean, scale = _fit_logistic(
                x_train, y_train, _family_weights(fold_train), l2)
            p_valid = _predict(fold_valid, model, mean, scale, fold_fill)
            family_briers.append(_metrics(fold_valid, p_valid)["family_balanced_brier"])
        cv_scores.append({
            "l2": l2,
            "leave_one_family_out_brier": (
                float(np.mean(family_briers)) if family_briers else None),
            "folds": len(family_briers),
        })
    eligible = [row for row in cv_scores if row["leave_one_family_out_brier"] is not None]
    selected = min(eligible, key=lambda row: row["leave_one_family_out_brier"])

    beta, mean, scale = _fit_logistic(x_fit, y_fit, fit_weights, selected["l2"])
    p_eval = _predict(source_eval, beta, mean, scale, fill)
    fit_prior = float(np.average(y_fit, weights=fit_weights))
    baseline = _metrics(source_eval, np.full(len(source_eval), fit_prior))
    calibrated = _metrics(source_eval, p_eval)
    return {
        "fit_status": "offline_grouped_cv_only",
        "fit_rows": len(source_fit),
        "evaluation_rows": len(source_eval),
        "fit_groups": sorted(fit_groups),
        "evaluation_groups": sorted(eval_groups),
        "fit_improvement_rate_family_balanced": fit_prior,
        "evaluation_improvement_rate_family_balanced": calibrated[
            "observed_improvement_rate_family_balanced"],
        "selected_l2_from_fit_family_cv": selected["l2"],
        "leave_one_fit_family_out_cv": cv_scores,
        "baseline_fit_prevalence": baseline,
        "calibrator": calibrated,
        "calibrator_minus_baseline": {
            "family_balanced_brier": (
                calibrated["family_balanced_brier"] - baseline["family_balanced_brier"]),
            "family_balanced_log_loss": (
                calibrated["family_balanced_log_loss"] - baseline["family_balanced_log_loss"]),
        },
        "standardized_coefficients": {
            **{name: float(beta[index]) for index, name in enumerate(FEATURES)},
            "intercept": float(beta[-1]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report, all_rows = _read_rows(args.input)
    split = report.get("family_split") or {}
    fit_groups = {str(x) for x in split.get("fit_groups", ())}
    eval_groups = {str(x) for x in split.get("evaluation_groups", ())}
    if not fit_groups or not eval_groups or fit_groups & eval_groups:
        raise ValueError("Input must declare nonempty, disjoint fit/evaluation groups")
    groups_present = {str(row.get("prompt_group_id")) for row in all_rows}
    if not (fit_groups | eval_groups).issubset(groups_present):
        raise ValueError("Family split references groups absent from paired rows")
    if any(row.get("group_identity") != "semantic_family" for row in all_rows):
        raise ValueError("All rows must be explicitly grouped by semantic prompt family")

    outputs = {}
    for source in SOURCES:
        source_rows = [row for row in all_rows if row.get("source") == source]
        outputs[source] = _fit_source(source_rows, fit_groups, eval_groups)
    result = {
        "schema": "ziwago.mesh_source_reliability_offline_eval.v1",
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "reliability_target": "P(source_on_improves_target_NLL | pretarget_source_features)",
        "target_leakage_rule": "outcome fields are labels only; feature whitelist is pretarget",
        "family_weighting": "each prompt family has equal total weight",
        "model": "L2 logistic regression; regularization chosen by leave-one-fit-family-out Brier",
        "features": list(FEATURES),
        "production_gate_active": False,
        "production_behavior_changed": False,
        "sources": outputs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        source: {
            "fit_status": values["fit_status"],
            "rows": [values.get("fit_rows"), values.get("evaluation_rows")],
            "selected_l2": values.get("selected_l2_from_fit_family_cv"),
            "brier_delta_vs_prior": values.get("calibrator_minus_baseline", {}).get(
                "family_balanced_brier"),
            "log_loss_delta_vs_prior": values.get("calibrator_minus_baseline", {}).get(
                "family_balanced_log_loss"),
        }
        for source, values in outputs.items()
    }, ensure_ascii=False, indent=2))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
