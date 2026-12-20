"""Tests for leakage-safe, same-state source reliability calibration records."""
from __future__ import annotations

import copy

import pytest

from ziwago.evaluation.mesh_source_reliability import (
    assess_source_reliability_fit,
    build_same_state_source_pairs,
    build_target_step_source_pairs,
)


def _condition(rank: int, nll: float, source: str | None = None):
    context = {
        "readout_norm": 0.0, "tdr_norm": 0.0,
        "episodic_norm": 0.0, "ca3_norm": 0.0,
        "source_score_diagnostics": {},
    }
    if source:
        context[f"{source}_norm"] = 1.0
        context["source_score_diagnostics"][source] = {
            "status": "measured_uncalibrated_scores",
            "candidate_count": 4, "selected_count": 4,
            "top1_softmax_weight": 0.4, "normalized_entropy": 0.8,
            "top1_raw_gap": 0.2, "selected_score_span": 0.7,
            "score_semantics": "uncalibrated_context_score_distribution",
        }
    return {"rows": [{
        "position": 0, "gold_token_id": 9, "target_rank": rank,
        "target_nll": nll, "mesh_context": context,
        "pretarget_state_id": "target-state-0", "snapshot_restored": True,
    }]}


def _report(improved_sources=("readout",)):
    conditions = {"mesh_only": _condition(100, 5.0)}
    for source in ("readout", "tdr", "episodic", "ca3"):
        if source in improved_sources:
            conditions[f"{source}_only"] = _condition(10, 4.0, source)
        else:
            conditions[f"{source}_only"] = _condition(110, 6.0, source)
    return {
        "state_control": "Each branch restores the same dynamic state and RNG before scoring.",
        "intervention_scope": "single_target_step_given_shared_prefix",
        "same_target_state_before_scoring": True,
        "conditions": conditions,
    }


def test_pairs_separate_pretarget_features_from_target_outcomes():
    report = _report()
    before = copy.deepcopy(report)
    rows = build_same_state_source_pairs(
        report, prompt_group_id="family-a", group_identity="semantic_family")
    assert report == before
    assert {row["source"] for row in rows} == {"readout", "tdr", "episodic", "ca3"}
    readout = next(row for row in rows if row["source"] == "readout")
    assert readout["same_state"] is True
    assert readout["intervention_scope"] == "single_target_step_given_shared_prefix"
    assert readout["pretarget_state_id"] == "target-state-0"
    assert readout["outcome"]["delta_nll_off_minus_on"] == 1.0
    assert readout["outcome"]["delta_rank_off_minus_on"] == 90
    assert readout["features"]["normalized_entropy"] == 0.8
    assert not any("target" in key or "nll" in key or "rank" in key
                   for key in readout["features"])


def test_pair_builder_rejects_non_matched_state_or_target():
    report = _report()
    report["conditions"]["readout_only"]["rows"][0]["gold_token_id"] = 10
    with pytest.raises(ValueError, match="target identity"):
        build_same_state_source_pairs(
            report, prompt_group_id="family-a", group_identity="semantic_family")


def test_trajectory_pair_is_not_claimed_as_same_target_state():
    report = _report()
    report.pop("same_target_state_before_scoring")
    report.pop("intervention_scope")
    rows = build_same_state_source_pairs(
        report, prompt_group_id="family-a", group_identity="semantic_family")
    assert rows
    assert all(row["same_initial_state"] for row in rows)
    assert all(row["same_state"] is False for row in rows)
    readiness = assess_source_reliability_fit(
        rows, fit_groups={"family-a"}, evaluation_groups={"family-b"})
    assert "target_state_not_matched" in readiness["reasons"]

    report = _report()
    report["state_control"] = "independent state per arm"
    with pytest.raises(ValueError, match="same-state"):
        build_same_state_source_pairs(
            report, prompt_group_id="family-a", group_identity="semantic_family")


def test_fit_readiness_rejects_one_prompt_family_and_missing_split():
    rows = build_same_state_source_pairs(
        _report(), prompt_group_id="family-a", group_identity="semantic_family")
    result = assess_source_reliability_fit(rows)
    assert result["fit_ready"] is False
    assert result["gate_active"] is False
    assert "fewer_than_two_independent_prompt_groups" in result["reasons"]
    assert "fit_and_evaluation_group_split_missing" in result["reasons"]


def test_fit_readiness_requires_disjoint_prompt_group_holdout():
    rows = []
    group_rows = {
        "family-a": _report(("readout", "episodic")),
        "family-b": _report(("tdr", "ca3")),
        "family-c": _report(("readout", "tdr")),
    }
    for group, report in group_rows.items():
        rows.extend(build_same_state_source_pairs(
            report, prompt_group_id=group, group_identity="semantic_family"))
    overlap = assess_source_reliability_fit(
        rows, fit_groups={"family-a", "family-b"},
        evaluation_groups={"family-b", "family-c"})
    assert overlap["fit_ready"] is False
    assert "fit_evaluation_group_overlap" in overlap["reasons"]

    separated = assess_source_reliability_fit(
        rows, fit_groups={"family-a", "family-b"},
        evaluation_groups={"family-c"})
    assert separated["fit_ready"] is True
    assert separated["gate_active"] is False


def test_target_step_pairs_require_the_same_restored_snapshot():
    on = _condition(10, 4.0, "readout")["rows"][0]
    off = _condition(100, 5.0)["rows"][0]
    branches = {
        source: {"on": [on], "off": [off]}
        for source in ("readout", "tdr", "episodic", "ca3")
    }
    rows = build_target_step_source_pairs(
        branches, prompt_group_id="family-a", group_identity="semantic_family")
    assert len(rows) == 4
    assert all(row["same_state"] for row in rows)
    assert all(row["pretarget_state_id"] == "target-state-0" for row in rows)

    branches["tdr"]["off"][0]["pretarget_state_id"] = "different-state"
    with pytest.raises(ValueError, match="pretarget state restore mismatch"):
        build_target_step_source_pairs(
            branches, prompt_group_id="family-a", group_identity="semantic_family")
