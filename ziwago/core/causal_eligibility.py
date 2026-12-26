"""Diagnostic-only eligibility for a proposed lazy transport interval.

Evidence must be supplied by an independent runtime observer. This module
does not establish the truth of evidence, execute transport or authorize skips.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class IntervalEvidence:
    start_tick: int
    end_tick: int
    next_event_tick: int | None = None
    event_schedule_complete: bool = False
    linear_model_verified: bool = False
    plasticity_accounted: bool = False
    rng_accounted: bool = False
    dependencies_accounted: bool = False
    threshold_lower_bound: float | None = None
    voltage_upper_bound: float | None = None
    error_upper_bound: float | None = None


@dataclass(frozen=True)
class EligibilityDecision:
    candidate: bool
    blockers: tuple[str, ...]
    execution_permitted: bool = False


def assess_interval(evidence: IntervalEvidence) -> EligibilityDecision:
    """Assess necessary conditions over (start_tick, end_tick], never authorize."""
    e = evidence
    blockers = []
    valid_ticks = (type(e.start_tick) is int and type(e.end_tick) is int
                   and 0 <= e.start_tick < e.end_tick)
    if not valid_ticks:
        blockers.append("invalid_interval")
    if e.event_schedule_complete is not True:
        blockers.append("unknown_event_schedule")
    if e.next_event_tick is not None:
        if type(e.next_event_tick) is not int or not valid_ticks:
            blockers.append("invalid_event_tick")
        elif e.next_event_tick <= e.end_tick:
            blockers.append("event_before_or_at_endpoint")
    for name in ("linear_model_verified", "plasticity_accounted",
                 "rng_accounted", "dependencies_accounted"):
        if getattr(e, name) is not True:
            blockers.append(name)
    bounds = (e.threshold_lower_bound, e.voltage_upper_bound, e.error_upper_bound)
    if not all(type(v) in (float, int) and math.isfinite(v) for v in bounds):
        blockers.append("missing_or_invalid_bounds")
    elif e.error_upper_bound < 0:
        blockers.append("negative_error_bound")
    elif not e.voltage_upper_bound + e.error_upper_bound < e.threshold_lower_bound:
        blockers.append("threshold_not_excluded")
    return EligibilityDecision(not blockers, tuple(blockers))
