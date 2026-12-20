"""Standalone NumPy metrics for the isolated vector reference."""

from collections.abc import Mapping
from itertools import zip_longest
from numbers import Integral, Real

import numpy as np


_PAIRS_PER_CLASS = 200
_SEEDS = (42, 43, 44)
_FIELDS = ("w", "r", "c", "b", "joint")
_MISSING_ROW = (None, None, None, None)


def _finite_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _similarities(values, name):
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain exactly 200 finite similarities") from exc
    if array.shape != (_PAIRS_PER_CLASS,) or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain exactly 200 finite similarities")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain exactly 200 finite similarities")
    return array


def calibrate_collisions(eq_similarities, diff_similarities):
    """The separation failure inequality follows the supplied specification verbatim."""
    eq = _similarities(eq_similarities, "eq_similarities")
    diff = _similarities(diff_similarities, "diff_similarities")
    tau_eq = float(np.quantile(eq, 0.05))
    tau_diff = float(np.quantile(diff, 0.95))
    return {
        "tau_eq": tau_eq,
        "tau_diff": tau_diff,
        "separation_failed": bool(tau_eq >= tau_diff),
        "calibration_pairs_per_class": _PAIRS_PER_CLASS,
    }


def collision_metrics(eq_test, diff_test, thresholds):
    """Measure strict exceedances without changing or recalibrating thresholds."""
    eq = _similarities(eq_test, "eq_test")
    diff = _similarities(diff_test, "diff_test")
    if not isinstance(thresholds, Mapping):
        raise ValueError("thresholds must be a mapping containing tau_eq and tau_diff")
    if "tau_eq" not in thresholds or "tau_diff" not in thresholds:
        raise ValueError("thresholds must contain tau_eq and tau_diff")
    tau_eq = _finite_number(thresholds["tau_eq"], "tau_eq")
    tau_diff = _finite_number(thresholds["tau_diff"], "tau_diff")
    return {
        "C_eq": float(np.mean(eq > tau_eq)),
        "C_diff": float(np.mean(diff > tau_diff)),
    }


def aggregate_seeds(records, bootstrap_n=10000, bootstrap_seed=2025):
    """All fields share seed-level resamples; standard deviations use ddof=1."""
    if not isinstance(records, Mapping) or set(records) != set(_SEEDS):
        raise ValueError("records must contain exactly seeds 42, 43, and 44")
    if any(not isinstance(records[seed], Mapping) for seed in _SEEDS):
        raise ValueError("each seed record must be a metric mapping")
    names = set(records[_SEEDS[0]])
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("metric names must be nonempty strings")
    if any(set(records[seed]) != names for seed in _SEEDS):
        raise ValueError("all seeds must have identical metric names")
    if (
        isinstance(bootstrap_n, (bool, np.bool_))
        or not isinstance(bootstrap_n, Integral)
        or bootstrap_n <= 0
    ):
        raise ValueError("bootstrap_n must be a positive integer")
    if (
        isinstance(bootstrap_seed, (bool, np.bool_))
        or not isinstance(bootstrap_seed, Integral)
        or bootstrap_seed < 0
    ):
        raise ValueError("bootstrap_seed must be a nonnegative integer")
    bootstrap_n = int(bootstrap_n)
    bootstrap_seed = int(bootstrap_seed)
    names = sorted(names)
    values = np.array(
        [
            [_finite_number(records[seed][name], f"seed {seed}, metric {name}") for name in names]
            for seed in _SEEDS
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, len(_SEEDS), size=(bootstrap_n, len(_SEEDS)))
    metrics = {}
    for column, name in enumerate(names):
        estimates = values[:, column]
        bootstrap_means = estimates[indices].mean(axis=1)
        metrics[name] = {
            "mean": float(estimates.mean()),
            "std": float(estimates.std(ddof=1)),
            "ci95": np.percentile(bootstrap_means, [2.5, 97.5]).tolist(),
            "by_seed": {str(seed): float(estimates[i]) for i, seed in enumerate(_SEEDS)},
        }
    return {
        "metrics": metrics,
        "bootstrap_unit": "seed",
        "bootstrap_n": bootstrap_n,
        "bootstrap_seed": bootstrap_seed,
    }


def _validate_rows(document, name, allow_none):
    for row in document:
        if not isinstance(row, tuple) or len(row) != 4:
            raise ValueError(f"{name} rows must be 4-tuples (w, r, c, b)")
        if not allow_none and any(value is None for value in row):
            raise ValueError("gold rows must not contain None")


def retrieval_metrics(gold_documents, predicted_documents):
    """Missing and extra rows count as failures, including all-None predictions."""
    if len(gold_documents) != len(predicted_documents):
        raise ValueError("gold and predicted document counts must match")
    if len(gold_documents) == 0:
        raise ValueError("at least one gold document is required")
    total_correct = np.zeros(len(_FIELDS), dtype=np.float64)
    macro_sum = np.zeros(len(_FIELDS), dtype=np.float64)
    total_rows = 0
    for gold, predicted in zip(gold_documents, predicted_documents):
        if len(gold) == 0:
            raise ValueError("empty gold documents are invalid")
        _validate_rows(gold, "gold", allow_none=False)
        _validate_rows(predicted, "predicted", allow_none=True)
        denominator = max(len(gold), len(predicted))
        correct = np.zeros(len(_FIELDS), dtype=np.float64)
        for gold_row, predicted_row in zip_longest(gold, predicted, fillvalue=_MISSING_ROW):
            matches = [
                expected is not None and actual is not None and expected == actual
                for expected, actual in zip(gold_row, predicted_row)
            ]
            correct[:4] += matches
            correct[4] += all(matches)
        total_correct += correct
        total_rows += denominator
        macro_sum += correct / denominator
    micro = total_correct / total_rows
    macro = macro_sum / len(gold_documents)
    return {
        **{f"Acc_{name}": float(micro[i]) for i, name in enumerate(_FIELDS)},
        **{f"Macro_{name}": float(macro[i]) for i, name in enumerate(_FIELDS)},
        **{f"correct_{name}": int(total_correct[i]) for i, name in enumerate(_FIELDS)},
        "micro_denominator": int(total_rows),
        "macro_denominator": len(gold_documents),
    }
