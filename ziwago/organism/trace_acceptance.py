"""Evidence-driven TRACE-FIRST gates for an exact disposable native receiver.

Scoring callbacks are trusted, independent evaluator code, not trainer
telemetry and not cryptographic proof. This module checks physical clocks,
case/slot inventories, retention and corridor evidence; it never commits a
candidate, unlocks learning, or calls a surrogate 'native'.
"""
from __future__ import annotations

import math
import time

from ziwago.organism.trainer_handoff import (
    HandoffError, PLAN_FORMAT, validate_plan, data_sha256, _tick,
    _validate_trace, _corridor_gate, _finite_number, _owned_evidence,
)
from ziwago.organism.native_slot_bundle import run_native_ablation

FORMAT = "ziwago.trace-acceptance-plan.v1"
ARMS = ("no_op", "decoder_only", "cortex_mesh_only", "full")


def validate_trace_acceptance_plan(plan):
    """Reuse the legacy fixed all-zone plan, plus a positive heldout gain."""
    if not isinstance(plan, dict) or plan.get("format") != FORMAT:
        raise HandoffError("Unknown TRACE-FIRST acceptance plan")
    validate_plan({**plan, "format": PLAN_FORMAT})
    _finite_number(plan.get("min_heldout_gain"), "minimum native heldout gain", minimum=1e-12, maximum=1)
    _finite_number(plan.get("min_fidelity_ratio"), "minimum fidelity ratio", minimum=0)
    _finite_number(plan.get("min_predicted_gain", 1e-9), "minimum predicted loss improvement", minimum=1e-12)
    horizon = plan["settling_ticks"] + plan["stable_ticks"]
    if "checkpoint_offsets" in plan:
        extra = plan["checkpoint_offsets"]
        if (not isinstance(extra, list) or any(type(i) is not int or not 0 < i < horizon for i in extra)
                or extra != sorted(set(extra))):
            raise HandoffError("Invalid predeclared intermediate checkpoint offsets")
    if "warmup_case_schedule" in plan:
        schedule=plan["warmup_case_schedule"]
        if (not isinstance(schedule,list) or len(schedule)!=horizon
                or any(not isinstance(c,str) or c not in plan["warmup_case_ids"] for c in schedule)):
            raise HandoffError("Invalid predeclared physical warmup case schedule")
    if "rolling_exposure" in plan:
        exposure = plan["rolling_exposure"]
        if not isinstance(exposure, dict) or set(exposure) != {"window_ticks", "min_active_per_zone"}:
            raise HandoffError("Invalid predeclared rolling exposure")
        width, minima = exposure["window_ticks"], exposure["min_active_per_zone"]
        if type(minima) is int:
            minima=[minima]*len(plan["zone_corridors"])
        if (type(width) is not int or not 1<=width<=plan["stable_ticks"]
                or not isinstance(minima,list) or len(minima)!=len(plan["zone_corridors"])
                or any(type(m) is not int or not 1<=m<=width for m in minima)):
            raise HandoffError("Invalid predeclared rolling exposure")
    return plan


def _case_score(value, *, native=False):
    if not isinstance(value, dict):
        raise HandoffError("Missing complete case score")
    loss = _finite_number(value.get("loss"), "case loss", minimum=0)
    positions = value.get("positions")
    if type(positions) is not int or positions < 1:
        raise HandoffError("Missing positive scored-position denominator")
    if not native:
        return {"loss": loss, "positions": positions}
    score = _finite_number(value.get("score"), "case score", minimum=0, maximum=1)
    if type(value.get("eventful")) is not bool or not isinstance(value.get("observed_output"), str):
        raise HandoffError("Native case lacks event status/raw output")
    ticks = value.get("physical_ticks")
    if type(ticks) is not int or ticks < 1:
        raise HandoffError("Native case lacks positive measured clock advance")
    # Eventless observations cannot be silently promoted to correct answers.
    if not value["eventful"] and score != 0:
        raise HandoffError("Eventless case has nonzero quality score")
    return {"loss": loss, "positions": positions, "score": score,
            "eventful": value["eventful"], "observed_output": value["observed_output"],
            "physical_ticks": ticks}


def _case_set(rows, cases, *, native=False):
    if not isinstance(rows, dict) or set(rows) != set(cases):
        raise HandoffError("Missing/extra case rows in fixed evaluation plan")
    return {case: _case_score(rows[case], native=native) for case in cases}


def _mean(values):
    return sum(values) / len(values)


def matched_fidelity_ratio(native_anchor, native_candidate, low_anchor, low_candidate, case_ids,
                           *, min_predicted_gain=1e-9, min_ratio=.25):
    """Aggregate paired equal-case loss differences on the exact same support.

    Loss definitions/denominators must be shared by the independent evaluator.
    Results steer fidelity/trust radius only, never acceptance by themselves.
    """
    if not isinstance(case_ids, (list, tuple)) or not case_ids or len(set(case_ids)) != len(case_ids):
        raise HandoffError("Explicit unique matched cases required")
    min_predicted_gain = _finite_number(min_predicted_gain, "minimum predicted gain", minimum=1e-12)
    min_ratio = _finite_number(min_ratio, "minimum fidelity ratio", minimum=0)
    a, b, l, m = [_case_set(v, case_ids) for v in (native_anchor, native_candidate, low_anchor, low_candidate)]
    if any(len({v[c]["positions"] for v in (a, b, l, m)}) != 1 for c in case_ids):
        raise HandoffError("Native/low-fidelity scored-position denominator mismatch")
    observed = _mean([a[c]["loss"] - b[c]["loss"] for c in case_ids])
    predicted = _mean([l[c]["loss"] - m[c]["loss"] for c in case_ids])
    if not math.isfinite(observed) or not math.isfinite(predicted):
        raise HandoffError("Nonfinite matched aggregate gain")
    if predicted < min_predicted_gain:
        return {"status": "UNINFORMATIVE_PREDICTION", "ratio": None, "pass": False,
                "observed_gain": observed, "predicted_gain": predicted, "recommendation": "REFINE_FIDELITY"}
    ratio = observed / predicted
    if not math.isfinite(ratio):
        raise HandoffError("Nonfinite fidelity ratio")
    passed = observed > 0 and ratio >= min_ratio
    recommendation = ("SHRINK_AND_RECAPTURE" if not passed else
                      "REVIEW_NEXT_BUDGET" if ratio >= .75 else "HOLD_RADIUS")
    return {"status": "MEASURED_ON_MATCHED_CASES", "ratio": ratio, "pass": passed,
            "observed_gain": observed, "predicted_gain": predicted,
            "recommendation": recommendation, "case_count": len(case_ids)}


def _native_endpoint(core, cases, probe):
    rows = {}
    for case in cases:
        start = _tick(core)
        with core.evaluation_context():
            measured = _owned_evidence(probe(core, case))
            ticks = _tick(core) - start
        if _tick(core) != start:
            raise HandoffError("Native case evaluation did not restore its clock")
        if not isinstance(measured, dict):
            raise HandoffError("Native case probe must return complete measured row")
        rows[case] = _case_score({**measured, "physical_ticks": ticks}, native=True)
    return rows


def _endpoint_gate(reference, observed, plan, *, initial_reference=None):
    held, old = plan["heldout_case_ids"], plan["retention_case_ids"]
    initial = reference if initial_reference is None else initial_reference
    if any(len({reference[c]["positions"], observed[c]["positions"], initial[c]["positions"]}) != 1
           for c in held + old):
        raise HandoffError("Native endpoint denominator mismatch")
    quality = _mean([observed[c]["score"] for c in held])
    gain = _mean([observed[c]["score"] - reference[c]["score"] for c in held])
    max_drop = float(plan.get("max_case_retention_drop", 0))

    def drops(base, other):
        return [c for c in old if base[c]["score"] - other[c]["score"] > max_drop + 1e-12]

    retention = drops(reference, observed)
    initial_drop = drops(initial, observed)
    baseline_drift = drops(initial, reference)
    missing = [c for c in held + old if not observed[c]["eventful"]]
    missing_ref = [c for c in old if not reference[c]["eventful"] or not initial[c]["eventful"]]
    floor = plan.get("min_baseline_retention_score")
    unproven = [c for c in old if not initial[c]["eventful"] or initial[c]["score"] <= 0]
    below_floor = [c for c in old if initial[c]["score"] < floor] if floor is not None else []
    return {"pass": quality >= plan["min_heldout_score"] and gain >= plan["min_heldout_gain"]
            and not retention and not initial_drop and not baseline_drift and not missing and not missing_ref and not below_floor,
            "heldout_score": quality, "heldout_gain": gain, "heldout_cases": len(held),
            "retention_cases": len(old), "retention_failures": retention,
            "initial_retention_failures": initial_drop, "baseline_drift_failures": baseline_drift,
            "baseline_stable": not baseline_drift and not missing_ref,
            "missing_candidate_events": missing, "missing_reference_retention": missing_ref,
            "baseline_unproven_retention": unproven, "baseline_below_competence_floor": below_floor}


def _endpoint_offsets(plan):
    n, stable = plan["settling_ticks"], plan["stable_ticks"]
    return sorted({0, n, n + stable, *plan.get("checkpoint_offsets", [])})


def _windowed_corridor(ticks, plan):
    """O(T*Z) rolling active exposure; dormant never interpreted as observed zero."""
    result = _corridor_gate(ticks, plan)
    exposure = plan.get("rolling_exposure")
    if exposure is None:
        return result
    width, minimum = exposure["window_ticks"], exposure["min_active_per_zone"]
    zones = len(plan["zone_corridors"])
    minima = [minimum]*zones if type(minimum) is int else minimum
    counts = [0] * zones
    first_violation = [None]*zones
    worst = [width] * zones
    windows = 0
    for i, row in enumerate(ticks):
        for z, obs in enumerate(row["zones"]):
            counts[z] += int(obs["active"])
            if i >= width:
                counts[z] -= int(ticks[i-width]["zones"][z]["active"])
        if i >= width - 1:
            windows += 1
            worst = [min(a, b) for a, b in zip(worst, counts)]
            for z in range(zones):
                if counts[z]<minima[z] and first_violation[z] is None:
                    first_violation[z]=ticks[i-width+1]["tick"]
    failures = [z for z in range(zones) if not windows or worst[z] < minima[z]]
    result.update(rolling_windows=windows, rolling_minimum_active_by_zone=worst if windows else None,
                  rolling_exposure_failures=failures, rolling_first_violation_tick_by_zone=first_violation)
    result["pass"] = result["pass"] and not failures
    return result


def _validate_report_trace(trace, plan, start):
    """Pure evidence check; actual clock equality additionally checked by runner."""
    expected = plan["settling_ticks"] + plan["stable_ticks"]
    if type(start) is not int or start < 0:
        raise HandoffError("Missing anchored start tick")
    # Reuse exact trace validation without interpreting caller telemetry as
    # native. The real wrapper additionally passes the measured organism.
    from types import SimpleNamespace
    simulated_clock = SimpleNamespace(chemistry=SimpleNamespace(tick=start + expected))
    return _validate_trace(simulated_clock, plan, start, trace, expected)


def _qualify_x(trace, endpoint_gates, plan):
    """Measured stable-suffix gate at predeclared endpoints.

    Exact x=0 is identifiable. For later coarse endpoints, the minimum
    between endpoints is unknown, return an upper bound only. Missing zone,
    instability or silence censors the result rather than assigning x=0.
    """
    T = plan["settling_ticks"] + plan["stable_ticks"]
    offset_rows = endpoint_gates
    for start in _endpoint_offsets(plan):
        if T - start < plan["stable_ticks"]:
            continue
        if not all(g["pass"] for k, g in offset_rows.items() if k >= start):
            continue
        corridor = _windowed_corridor(trace[start:], plan)
        if corridor["pass"]:
            return {"status": "FIRST_TICK_AND_STABLE" if start == 0 else "COARSE_UPPER_BOUND",
                    "x_ticks": 0 if start == 0 else None, "x_upper_bound_ticks": start,
                    "minimum_between_endpoints_not_established": start != 0,
                    "censored": False, "corridor": corridor}
    return {"status": "CENSORED_UNPROVEN", "x_ticks": None, "x_upper_bound_ticks": None,
            "minimum_between_endpoints_not_established": True, "censored": True,
            "observed_budget_ticks": T, "corridor": _windowed_corridor(trace, plan)}


def evaluate_trace_acceptance(plan, report, *, expected_plan_sha256, expected_dataset_sha256,
                              expected_runtime_sha256, expected_bundle_sha256, expected_native_slots,
                              low_fidelity=None):
    """Check trusted independent staged telemetry, always stage-only.

    Four complete matched native arms and pinned case definitions are required.
    Pure evaluation is independently testable, not proof of actual execution;
    use run_trace_attribution to get measured-clock telemetry. A passing result
    authorizes investigation only, not installation or live learning release.
    """
    validate_trace_acceptance_plan(plan)
    if data_sha256(plan) != expected_plan_sha256 or plan["dataset_sha256"] != expected_dataset_sha256:
        raise HandoffError("Acceptance plan/dataset identity changed")
    if (not isinstance(report, dict) or report.get("status") != "ATTRIBUTION_ONLY_NOT_ACCEPTED" or
            report.get("original_restored") is not True or report.get("assimilation_claimed") is not False or
            report.get("plan_sha256") != expected_plan_sha256 or
            report.get("dataset_sha256") != expected_dataset_sha256 or
            report.get("runtime_sha256") != expected_runtime_sha256 or
            report.get("bundle_sha256") != expected_bundle_sha256 or
            not isinstance(report.get("arms"), dict) or set(report["arms"]) != set(ARMS)):
        raise HandoffError("Incomplete attribution or wrong recipient/candidate/plan identity")
    slots = set(expected_native_slots)
    required_slots = {f"cortex/{i}" for i in range(len(plan["zone_corridors"]))} | {"mesh", "decoder_sll"}
    if slots != required_slots or len(slots) != len(expected_native_slots):
        raise HandoffError("All native zone, Mesh and decoder owners required")
    expected = {"no_op": set(), "decoder_only": {"decoder_sll"},
                "cortex_mesh_only": slots - {"decoder_sll"}, "full": slots}
    cases = plan["heldout_case_ids"] + plan["retention_case_ids"]
    offsets = _endpoint_offsets(plan)
    validated = {}
    anchor_tick = None
    for arm in ARMS:
        row = report["arms"][arm]
        if (not isinstance(row, dict) or not isinstance(row.get("selected_slots"), list) or
                len(row["selected_slots"]) != len(expected[arm]) or set(row["selected_slots"]) != expected[arm] or
                not isinstance(row.get("probe"), dict)):
            raise HandoffError("Wrong attribution arm slot inventory")
        probe = row["probe"]
        start_tick = probe.get("start_tick")
        if anchor_tick is None:
            anchor_tick = start_tick
        if start_tick != anchor_tick:
            raise HandoffError("Arms do not share physical-time anchor")
        if probe.get("learning_during_warmup") is not False:
            raise HandoffError("Warmup must be read-only chemistry trajectory")
        endpoints = probe.get("endpoints")
        if not isinstance(endpoints, dict) or set(endpoints) != {str(k) for k in offsets}:
            raise HandoffError("Missing fixed-offset native endpoints")
        trace = _validate_report_trace(probe.get("warmup_trace"), plan, start_tick)

        timings = probe.get("warmup_wall_seconds_by_offset")
        if timings is not None:
            if not isinstance(timings, dict) or set(timings) != {str(k) for k in offsets}:
                raise HandoffError("Missing warmup timing at fixed endpoints")
            timings = {k: _finite_number(timings[str(k)], "cumulative measured warmup wall seconds", minimum=0)
                       for k in offsets}
            if timings[0] != 0 or any(timings[a] > timings[b] for a, b in zip(offsets, offsets[1:])):
                raise HandoffError("Nonmonotone warmup wall cost")
        validated[arm] = {"endpoints": {k: _case_set(endpoints[str(k)], cases, native=True) for k in offsets},
                          "trace": trace, "timings": timings}
    def schedule(arm):
        return [(r["tick"], r["case_id"]) for r in validated[arm]["trace"]]
    if any(schedule(arm) != schedule("no_op") for arm in ARMS[1:]):
        raise HandoffError("Arms do not share matched warmup schedule")
    if ("warmup_case_schedule" in plan and
            [r["case_id"] for r in validated["no_op"]["trace"]]!=plan["warmup_case_schedule"]):
        raise HandoffError("Warmup trace differs from pinned case schedule")
    reference = validated["no_op"]["endpoints"]
    summary = {}
    # Use same-time no-op as reference (not a lucky earlier/fresh state).
    for arm in ARMS[1:]:
        gates = {k: _endpoint_gate(reference[k], validated[arm]["endpoints"][k], plan, initial_reference=reference[0]) for k in offsets}
        x = _qualify_x(validated[arm]["trace"], gates, plan)
        summary[arm] = {"endpoint_gates": gates, "settling": x}
    # Fidelity is a distinct check; require it for readiness, do not claim a
    # number from unmatched/absent surrogate telemetry.
    if low_fidelity is None:
        fidelity = {"status": "NOT_MEASURED", "ratio": None, "pass": False}
    else:
        if not isinstance(low_fidelity, dict) or set(low_fidelity) != {"anchor", "candidate"}:
            raise HandoffError("Explicit paired low-fidelity rows required")
        held = plan["heldout_case_ids"]
        fidelity = matched_fidelity_ratio(
            {c: reference[0][c] for c in held},
            {c: validated["full"]["endpoints"][0][c] for c in held},
            low_fidelity["anchor"], low_fidelity["candidate"], held,
            min_predicted_gain=plan.get("min_predicted_gain", 1e-9),
            min_ratio=plan["min_fidelity_ratio"])
    full = summary["full"]
    full_score = full["endpoint_gates"][offsets[-1]]["heldout_score"]
    decoder_score = summary["decoder_only"]["endpoint_gates"][offsets[-1]]["heldout_score"]
    x_upper = full["settling"]["x_upper_bound_ticks"]
    timings = validated["full"]["timings"]
    pretrain = report.get("reported_pretrain_seconds")
    measured_ratio = None
    if pretrain is not None:
        pretrain = _finite_number(pretrain, "reported pretrain duration", minimum=1e-9)
        if x_upper is not None and timings is not None:
            measured_ratio = timings[x_upper] / pretrain
    cost_pass = ("max_warmup_to_pretrain_ratio" not in plan or
                 (measured_ratio is not None and measured_ratio <= plan["max_warmup_to_pretrain_ratio"]))
    ready = (not full["settling"]["censored"] and fidelity["pass"] and cost_pass)
    return {"status": "PASS_STAGED_GATES_REVIEW_ONLY" if ready else "REJECTED_OR_INCOMPLETE_STAGED_GATES",
            "plan_sha256": expected_plan_sha256, "dataset_sha256": expected_dataset_sha256,
            "runtime_sha256": expected_runtime_sha256, "bundle_sha256": expected_bundle_sha256,
            "arms": summary, "fidelity": fidelity,
            "full_minus_decoder_only_final_score": full_score - decoder_score,
            "cost_gate_pass": cost_pass, "measured_warmup_wall_to_reported_pretrain_ratio": measured_ratio,
            "x_ticks": full["settling"]["x_ticks"],
            "x_upper_bound_ticks": full["settling"]["x_upper_bound_ticks"],
            "requires_live_retention_trial": True, "online_learning_tested": False,
            "assimilation_claimed": False, "release_permitted": False,
            "original_restored": True,
            "evidence_scope": "independent staged case scoring and read-only chemistry trajectory; no live commit"}


def run_trace_attribution(core, export, candidate, plan, *, probe, advance_warmup,
                          expected_plan_sha256, evaluation_dataset_sha256, low_fidelity=None,
                          disposable=False, reported_pretrain_seconds=None):
    """Actual matched disposable native probes using existing transactional stage.

    probe(core, case_id) returns score [0,1], loss, scored positions, eventful
    and raw observed_output. advance_warmup(core, fit_ids, count) advances
    exactly count actual native ticks and returns fresh all-zone/norm rows
    (trainer_handoff._validate_trace schema). This checks actual clock advance,
    not caller-proposed physical ticks. No warmup learning or release.
    """
    if disposable is not True:
        raise HandoffError("Explicit disposable exact-state stage required")
    source_plan = plan
    plan = _owned_evidence(plan)
    validate_trace_acceptance_plan(plan)
    if data_sha256(plan) != expected_plan_sha256 or plan["dataset_sha256"] != evaluation_dataset_sha256:
        raise HandoffError("Acceptance plan/dataset identity changed")
    if len(plan["zone_corridors"]) != core.moe_cortex.n_columns:
        raise HandoffError("All original zones must be calibrated")
    cases = plan["heldout_case_ids"] + plan["retention_case_ids"]
    offsets = _endpoint_offsets(plan)
    # Freeze caller-owned surrogate rows before native callbacks. Their
    # denominators are compared with measured endpoints only after execution,
    # but their schema/identity must not adapt to those measured outcomes.
    source_low_fidelity=low_fidelity
    low_fidelity=_owned_evidence(low_fidelity)
    low_fidelity_sha=data_sha256(low_fidelity)
    if low_fidelity is not None:
        if not isinstance(low_fidelity,dict) or set(low_fidelity)!={"anchor","candidate"}:
            raise HandoffError("Explicit paired low-fidelity rows required")
        held=plan["heldout_case_ids"]
        low_anchor=_case_set(low_fidelity["anchor"],held)
        low_candidate=_case_set(low_fidelity["candidate"],held)
        if any(low_anchor[c]["positions"]!=low_candidate[c]["positions"] for c in held):
            raise HandoffError("Low-fidelity scored-position denominator mismatch")
    # The native runner validates malformed artifacts before any stage.
    original=export.get("original") if isinstance(export,dict) else None
    source_runtime_sha=original.get("runtime_sha256") if isinstance(original,dict) else None
    source_bundle_sha=candidate.get("bundle_sha256") if isinstance(candidate,dict) else None

    def evaluate_arm(c):
        start = _tick(c)
        endpoints = {"0": _native_endpoint(c, cases, probe)}
        trace = []
        timings = {"0": 0.0}
        elapsed = 0.0
        with c.evaluation_context():
            for previous, end in zip(offsets, offsets[1:]):
                count = end - previous
                offset = _tick(c)
                if offset != start + previous:
                    raise HandoffError("Warmup is not one continuous physical trajectory")
                began = time.perf_counter()
                observations = advance_warmup(c, tuple(plan["warmup_case_ids"]), count)
                elapsed += time.perf_counter() - began
                timings[str(end)] = elapsed
                trace.extend(_validate_trace(c, plan, offset, observations, count))
                endpoints[str(end)] = _native_endpoint(c, cases, probe)
        if _tick(c) != start:
            raise HandoffError("Warmup trajectory did not roll back")
        return {"start_tick": start, "endpoints": endpoints, "warmup_trace": trace,
                "learning_during_warmup": False, "warmup_wall_seconds_by_offset": timings}

    raw = run_native_ablation(core, export, candidate, evaluate_arm, disposable=True)
    if data_sha256(source_plan) != expected_plan_sha256:
        raise HandoffError("Acceptance plan changed during native attribution")
    if data_sha256(source_low_fidelity)!=low_fidelity_sha:
        raise HandoffError("Low-fidelity evidence changed during native attribution")
    raw.update(plan_sha256=expected_plan_sha256, dataset_sha256=evaluation_dataset_sha256,
               runtime_sha256=source_runtime_sha, bundle_sha256=source_bundle_sha,
               reported_pretrain_seconds=reported_pretrain_seconds)
    return {"attribution": raw, "gates": evaluate_trace_acceptance(
        plan, raw, expected_plan_sha256=expected_plan_sha256,
        expected_dataset_sha256=evaluation_dataset_sha256,
        expected_runtime_sha256=source_runtime_sha,
        expected_bundle_sha256=source_bundle_sha,
        expected_native_slots=list(export["weights"]), low_fidelity=low_fidelity)}
