from dataclasses import replace

import pytest

from ziwago.core.causal_eligibility import IntervalEvidence, assess_interval


SAFE = IntervalEvidence(
    10, 20, next_event_tick=21, event_schedule_complete=True,
    linear_model_verified=True, plasticity_accounted=True,
    rng_accounted=True, dependencies_accounted=True,
    threshold_lower_bound=-50., voltage_upper_bound=-60.,
    error_upper_bound=1.,
)


def test_candidate_never_authorizes_execution():
    decision = assess_interval(SAFE)
    assert decision.candidate
    assert not decision.blockers
    assert not decision.execution_permitted


def test_unknown_evidence_fails_closed():
    assert not assess_interval(IntervalEvidence(10, 20)).candidate


@pytest.mark.parametrize("field,value,reason", [
    ("end_tick", 10, "invalid_interval"),
    ("next_event_tick", 20, "event_before_or_at_endpoint"),
    ("next_event_tick", 15, "event_before_or_at_endpoint"),
    ("next_event_tick", 21.5, "invalid_event_tick"),
    ("event_schedule_complete", False, "unknown_event_schedule"),
    ("linear_model_verified", False, "linear_model_verified"),
    ("plasticity_accounted", False, "plasticity_accounted"),
    ("rng_accounted", False, "rng_accounted"),
    ("dependencies_accounted", False, "dependencies_accounted"),
    ("voltage_upper_bound", float("nan"), "missing_or_invalid_bounds"),
    ("threshold_lower_bound", None, "missing_or_invalid_bounds"),
    ("error_upper_bound", -1., "negative_error_bound"),
    ("error_upper_bound", 10., "threshold_not_excluded"),
    ("error_upper_bound", 11., "threshold_not_excluded"),
])
def test_blockers(field, value, reason):
    decision = assess_interval(replace(SAFE, **{field: value}))
    assert not decision.candidate
    assert not decision.execution_permitted
    assert reason in decision.blockers
