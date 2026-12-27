"""Wave44: bounded matched native sleep experiment on a disposable Flat.

The retention panel is operator-pinned, never a teacher input. Results do not
authorize deployment. Missing native wake or learned recall means no conclusion.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import Counter
import math
import time

from tools.probes.causal_context_atlas import _anchor_api, _digest, _require, _sha


ARMS = ("no_replay", "qualified_priority", "balanced")
RESILIENCE_ARMS = (*ARMS, "resilient")
HOMEOSTASIS_ARMS = (*RESILIENCE_ARMS, "homeostatic")
RECALL_STATES = ("correct", "incorrect", "unavailable")


@dataclass(frozen=True)
class RetentionCase:
    case_id: str
    family_id: str
    prompt: str
    accepted_responses: tuple[str, ...]


def panel_sha256(cases):
    return _digest([asdict(c) for c in cases])


def validate_panel(cases, expected_sha256, *, max_cases=8):
    cases = tuple(cases)
    _require(type(max_cases) is int and max_cases > 0 and 0 < len(cases) <= max_cases,
             "Invalid retention panel size")
    _require(all(type(c) is RetentionCase and
                 all(isinstance(s, str) and s.strip() for s in (c.case_id, c.family_id, c.prompt))
                 and isinstance(c.accepted_responses, tuple) and 0 < len(c.accepted_responses) <= 16
                 and len(c.prompt) <= 8192
                 and all(isinstance(s, str) and s.strip() and len(s) <= 8192
                         for s in c.accepted_responses)
                 for c in cases), "Invalid retention cases")
    _require(len({c.case_id for c in cases}) == len(cases)
             and len({c.prompt.strip() for c in cases}) == len(cases),
             "Duplicate retention case or prompt")
    _require(_sha(expected_sha256) and panel_sha256(cases) == expected_sha256,
             "Retention panel differs from independently pinned digest")
    return cases


def classify_recall(output, accepted_ids, eos):
    """Only free beam decoding, exact surface IDs and committed EOS qualify."""
    if output.get("main_beam_entered") is not True or output.get("generation_route") != "beam_decoder":
        return "unavailable"
    ids = output.get("selected_surface_token_ids")
    decisions = output.get("selected_decoder_decision_token_ids")
    if (not isinstance(ids, list) or not isinstance(decisions, list)
            or any(type(t) is not int or t < 0 for t in ids + decisions)):
        return "unavailable"
    if not decisions or output.get("generation_finish_reason") in ("no_mesh_event", "empty_distribution"):
        return "unavailable"
    if (output.get("generation_finish_reason") != "learned_eos"
            or output.get("eos_selected") is not True or not decisions or decisions[-1] != eos):
        return "incorrect"
    return "correct" if tuple(ids) in accepted_ids else "incorrect"


def retention_screen(cases, baseline, arms, *, min_known_families=2, candidate_arm="balanced"):
    """No average can hide forgetting one previously correct case.

    Inputs are observations, not proof of their provenance; only run_experiment
    captures them and verifies rollback. A missing observation never passes.
    """
    _require(type(min_known_families) is int and min_known_families > 0,
             "Invalid known-family floor")
    _require(candidate_arm in ("balanced", "resilient", "homeostatic"), "Unknown candidate arm")
    expected_arms = {"balanced": ARMS, "resilient": RESILIENCE_ARMS,
                     "homeostatic": HOMEOSTASIS_ARMS}[candidate_arm]
    keys = {c.case_id for c in cases}
    _require(len(keys) == len(cases) and bool(keys) and set(arms) == set(expected_arms),
             "Incomplete retention comparison")
    for mapping in (baseline, *(arms[a] for a in expected_arms)):
        _require(set(mapping) == keys and all(v in RECALL_STATES for v in mapping.values()),
                 "Missing or invalid matched recall observation")
    known = {k for k, v in baseline.items() if v == "correct"}
    families = {c.family_id for c in cases if c.case_id in known}
    results = {}
    for arm in expected_arms:
        observations = arms[arm]
        results[arm] = {
            "retained": sorted(k for k in known if observations[k] == "correct"),
            "forgotten": sorted(k for k in known if observations[k] == "incorrect"),
            "unavailable": sorted(k for k in known if observations[k] == "unavailable"),
            "new_correct": sorted(k for k in keys-known if observations[k] == "correct"),
        }
    if len(families) < min_known_families:
        status = "INCONCLUSIVE_BASELINE"
    elif any(results[a]["unavailable"] for a in expected_arms):
        status = "INCONCLUSIVE_MISSING_RECALL"
    elif results["no_replay"]["forgotten"]:
        status = "INCONCLUSIVE_CONTROL_REGRESSION"
    elif results[candidate_arm]["forgotten"]:
        status = "RETENTION_REGRESSION"
    else:
        status = "NO_OBSERVED_" + candidate_arm.upper() + "_FORGETTING"
    return {"status": status, "baseline_known_cases": sorted(known),
            "baseline_known_families": sorted(families), "arms": results,
            "release_permitted": False}


class _RollbackArm(Exception):
    """Sentinel to exit the repository's full checkpoint transaction."""


def run_experiment(core, cases, *, expected_panel_sha256, anchor_path, anchor_receipt,
                   disposable=False, sleep_ticks=128, max_cases=8, max_tokens=16,
                   max_prompt_tokens=64, min_known_families=2, max_seconds=300.,
                   compare_resilience=False, _pressure_plan=None, _pressure_capacity=None,
                   _max_training_ticks=4096, compare_homeostasis=False, cycles=1, _stress_plan=None):
    """Matched fixed-tick trajectories; naturally wake or abstain.

    Wave44 defaults to three arms. Wave45 adds a fourth opt-in arm and,
    through run_resilience_experiment, a pinned native training pressure plan.
    Wave46 adds a fifth arm and matched fixed budgets for repeated complete
    native NREM/REM/wake cycles; no forcing wake to complete a cycle.

    No forced wake, teacher prompts, training on the panel, candidate export,
    or live installation. Requires exclusive disposable recipient. Sleep tick
    limit is exact; generation/time limits are cooperative between cases.
    """
    _require(disposable is True, "Explicit disposable recipient required")
    _require(not getattr(core, "_evaluation_depth", 0), "Cannot start inside read-only evaluation")
    # These hooks can perform arbitrary external writes that runtime rollback
    # cannot undo. Refuse before preflight or any native tick/generation.
    for hook in ("external_sleep_phase_fn", "external_grounding_verifier_fn",
                 "external_think_resolver_fn"):
        _require(getattr(core, hook, None) is None,
                 "Nontransactional external callback: " + hook)
    _require(all(type(n) is int and n > 0 for n in
                 (sleep_ticks, max_tokens, max_prompt_tokens, min_known_families))
             and sleep_ticks <= 4096 and max_tokens <= 64 and max_prompt_tokens <= 256
             and type(max_cases) is int and 0 < max_cases <= 32 and type(max_seconds) in (float, int)
             and math.isfinite(max_seconds) and max_seconds > 0,
             "Invalid bounded experiment")
    _require(type(compare_resilience) is bool and type(compare_homeostasis) is bool and
             type(cycles) is int and 1 <= cycles <= 4 and cycles * sleep_ticks <= 16384 and
             (_pressure_plan is None or compare_resilience) and
             (not compare_homeostasis or (compare_resilience and _pressure_plan is not None)) and
             (compare_homeostasis or cycles == 1), "Invalid comparison mode")
    experiment_arms = HOMEOSTASIS_ARMS if compare_homeostasis else RESILIENCE_ARMS if compare_resilience else ARMS
    candidate_arm = "homeostatic" if compare_homeostasis else "resilient" if compare_resilience else "balanced"
    if _stress_plan is not None:
        from tools.probes.memory_stress import StressPlan
        _require(compare_homeostasis and type(_stress_plan) is StressPlan
                 and _stress_plan.combined == _pressure_plan and len(_stress_plan.stages) == cycles,
                 "Invalid sequential stress plan")
    cases = validate_panel(cases, expected_panel_sha256, max_cases=max_cases)
    started = time.monotonic()
    def check_time():
        if time.monotonic() - started >= max_seconds:
            raise TimeoutError("Memory consolidation time budget; no partial report")

    from ziwago.organism.flat import _checkpoint_restore_transaction
    import torch

    preflight, assert_current = _anchor_api()
    proof = preflight(core, anchor_path, anchor_receipt)
    anchor = anchor_receipt["anchor"]
    _require(proof["status"] == "EXACT_ANCHOR_VERIFIED" and proof["anchor"] == anchor
             and proof["restore_verified"] is True and proof["original_restored"] is True,
             "Exact preflight required")
    _require(core.chemistry.is_awake and core.chemistry.phase == "awake"
             and core.learning_enabled and core.life.learning_enabled
             and core.life.cfg.language_full_window, "Awake learning-capable Flat required")
    eos = core.eos_token_id
    registered = core.spiking_language_loop.token_to_col
    _require(type(eos) is int and eos in registered, "Registered native EOS required")
    accepted, prompts = {}, set()
    native_pressure = None
    try:
        with core.evaluation_context(strict_content=True):
            for case in cases:
                prompt_ids = tuple(core.encode_text(case.prompt))
                options = tuple(tuple(core.encode_text(r)) for r in case.accepted_responses)
                _require(0 < len(prompt_ids) <= max_prompt_tokens and prompt_ids not in prompts,
                         "Duplicate or oversized native prompt")
                prompts.add(prompt_ids)
                _require(all(0 < len(r) < max_tokens and eos not in r and
                             all(t in registered for t in r) for r in options),
                         "Registered response and EOS must fit generation budget")
                accepted[case.case_id] = options
            if _pressure_plan is not None:
                from tools.probes.memory_resilience import prepare_native_pairs
                native_pressure = prepare_native_pairs(
                    core, _pressure_plan, prompts, {c.family_id for c in cases})
    finally:
        assert_current(core, anchor_receipt)

    def recall_prompt(prompt, accepted_ids):
        check_time()
        if not core.chemistry.is_awake:
            return {"status": "unavailable", "reason": "not_awake", "physical_ticks": 0}
        with core.evaluation_context(strict_content=True):
            tick = int(core.chemistry.tick)
            out = core.pure_neural_generate_response(
                prompt, max_tokens=max_tokens, use_ngrams=False,
                enable_active_inference=False, release_adaptation=False)
            ticks = int(core.chemistry.tick) - tick
            state = (classify_recall(out, accepted_ids, eos)
                     if ticks > 0 else "unavailable")
            row = {
                "status": state, "physical_ticks": ticks,
                "response": out.get("pure_weight_generated_response"),
                "finish_reason": out.get("generation_finish_reason"),
                "surface_ids": out.get("selected_surface_token_ids"),
                "decoder_ids": out.get("selected_decoder_decision_token_ids"),
            }
        check_time()
        return row

    def panel():
        return {case.case_id: recall_prompt(case.prompt, accepted[case.case_id]) for case in cases}

    def train_recall():
        # Descriptive recall of actual training prompts, NOT independent
        # generalization. Labels only score generated output after decoding.
        rows = {}
        for pair in _pressure_plan.pairs:
            if len(pair.answer_ids) >= max_tokens or len(pair.prompt_ids) > max_prompt_tokens:
                rows[pair.key] = {"status": "unavailable", "reason": "generation_budget", "physical_ticks": 0}
            else:
                rows[pair.key] = recall_prompt(pair.prompt, (pair.answer_ids,))
        return rows

    try:
        baseline = panel()
        train_baseline = train_recall() if compare_homeostasis else None
    finally:
        assert_current(core, anchor_receipt)

    reports = {}
    for arm in experiment_arms:
        check_time()
        assert_current(core, anchor_receipt)
        try:
            with _checkpoint_restore_transaction(core):
                life, chem = core.life, core.chemistry
                life.cfg.replay_qualification_enabled = True
                life.cfg.replay_balanced_enabled = arm in ("balanced", "resilient", "homeostatic")
                # Wave44 remains an exact three-arm comparison even if the
                # source anchor was created with Wave45 enabled.
                life.cfg.replay_resilience_enabled = arm in ("resilient", "homeostatic")
                if arm == "homeostatic":
                    life.cfg.replay_homeostasis_enabled = True
                else:
                    life.cfg.__dict__.pop("replay_homeostasis_enabled", None)
                life.cfg.replay_audit_enabled = True
                pressure = None
                if native_pressure is not None and _stress_plan is None:
                    from tools.probes.memory_resilience import run_native_pressure
                    life.cfg.replay_capacity = _pressure_capacity
                    life.cfg.validate_controls()
                    pressure = run_native_pressure(
                        core, _pressure_plan, native_pressure, _pressure_capacity,
                        _max_training_ticks, check_time)
                life.cfg.validate_controls()
                train_after_pressure = train_recall() if compare_homeostasis and _stress_plan is None else None
                cycle_reports = []
                for cycle_index in range(cycles):
                    life, chem = core.life, core.chemistry
                    stage_extra = {}
                    if _stress_plan is not None:
                        from tools.probes.memory_resilience import run_native_pressure
                        stage = _stress_plan.stages[cycle_index]
                        index = sum(len(p.pairs) for p in _stress_plan.stages[:cycle_index])
                        stage_pairs = native_pressure[index:index+len(stage.pairs)]
                        life.cfg.replay_capacity = _pressure_capacity
                        life.cfg.validate_controls()
                        train_before = train_recall()
                        stage_training = run_native_pressure(
                            core, stage, stage_pairs, _pressure_capacity, _max_training_ticks, check_time,
                            wave_offset=index)
                        stage_extra = {
                            "stage_training": stage_training,
                            "train_recall_before_pressure": train_before,
                            "train_recall_after_pressure": train_recall(),
                            "protected_after_pressure": panel(),
                        }
                        if cycle_index == 0:
                            pressure = stage_training
                            train_after_pressure = stage_extra["train_recall_after_pressure"]
                        life, chem = core.life, core.chemistry
                    life.sleep_report = {}
                    start, before_queue, before_events = int(chem.tick), len(life.replay), life.replay_events
                    if arm == "no_replay":
                        # Suppress only the cortical tagged queue selector for the
                        # fixed budget; other physiology/replay paths stay native.
                        life.last_replay_ms = chem.time_ms + (sleep_ticks + 1) * 2.
                    phase_start = len(chem.phase_events)
                    chem.request_sleep()
                    phases = Counter()
                    cue = torch.zeros(life.n_input, device=core.moe_cortex.columns[0].w_ff.w_fast.device)
                    min_atp, max_ado = 1., 0.
                    for _ in range(sleep_ticks):
                        check_time()
                        life.tick(core, cue)
                        phases[chem.phase] += 1
                        if compare_homeostasis:
                            min_atp = min(min_atp, float(chem.zone_atp.min()))
                            max_ado = max(max_ado, float(chem.zone_ado.max()))
                    _require(int(chem.tick) - start == sleep_ticks, "Unmatched native physical tick budget")
                    report = life.sleep_report
                    tagged = report.get("cortical_tagged_replay", {})
                    capture = report.get("cortical_tagged_replay_audit", {})
                    locators = tagged.get("locators", [])
                    known_events = {r["event_id"] for r in locators
                                    if r.get("status") == "present" and isinstance(r.get("event_id"), str)
                                    and r.get("applied_transfer_l1", 0) > 0}
                    cycle_row = {
                        "start_tick": start, "physical_ticks": sleep_ticks, "phase_ticks": dict(phases),
                        "end_phase": chem.phase, "queue_before": before_queue, "queue_after": len(life.replay),
                        "replay_attempts": life.replay_events - before_events,
                        "applied_transfer_l1": tagged.get("applied_transfer_l1", 0.),
                        "positive_located_captures": sum(r.get("status") == "present"
                              and r.get("applied_transfer_l1", 0) > 0 for r in locators),
                        "distinct_positive_located_events": len(known_events),
                        "locator_omitted": tagged.get("locator_omitted", 0),
                        "qualification": report.get("cortical_replay_qualification", {}),
                        "balance": report.get("cortical_replay_balance", {}),
                        "audit": capture,
                        **({"training_pressure": pressure} if pressure is not None and not compare_homeostasis else {}),
                        "recall": panel(),
                        **stage_extra,
                    }
                    if compare_homeostasis:
                        from tools.probes.memory_homeostasis import natural_cycle
                        transitions = [dict(p) for p in chem.phase_events[phase_start:]]
                        cycle_row.update(
                            cycle=cycle_index+1, phase_transitions=transitions,
                            natural_cycle=natural_cycle(transitions, phases, chem.phase),
                            min_zone_atp=min_atp, max_zone_ado=max_ado,
                            homeostasis=report.get("cortical_replay_homeostasis", {}),
                            train_recall=train_recall(),
                        )
                    cycle_reports.append(cycle_row)
                    if compare_homeostasis and not cycle_row["natural_cycle"]:
                        break
                if compare_homeostasis:
                    reports[arm] = {
                        "cycles": cycle_reports, "end_phase": chem.phase,
                        "physical_ticks": sum(r["physical_ticks"] for r in cycle_reports),
                        "replay_attempts": sum(r["replay_attempts"] for r in cycle_reports),
                        "applied_transfer_l1": sum(r["applied_transfer_l1"] for r in cycle_reports),
                        "training_pressure": pressure,
                        "train_recall_after_pressure": train_after_pressure,
                    }
                else:
                    reports[arm] = cycle_reports[0]
                raise _RollbackArm()
        except _RollbackArm:
            pass
        finally:
            assert_current(core, anchor_receipt)
    check_time()
    if compare_homeostasis:
        from tools.probes.memory_homeostasis import screen_cycles, summarize_acquisition
        screen = screen_cycles(cases, baseline, reports, cycles,
                               min_known_families=min_known_families)
        retention, status = screen["retention"], screen["status"]
        control_clear = screen["control_clear"]
        matched_wake = screen["matched_natural_cycles"]
        audit_clear = screen["transfer_audit_clear"]
        acquisition = summarize_acquisition(train_baseline, reports) if _stress_plan is None else None
        if _stress_plan is not None:
            from tools.probes.memory_stress import stress_profile
            stress = stress_profile(_stress_plan, cases, baseline, train_baseline, reports)
    else:
        statuses = lambda rows: {k: v["status"] for k, v in rows.items()}
        retention = retention_screen(cases, statuses(baseline),
                                     {a: statuses(reports[a]["recall"]) for a in experiment_arms},
                                     min_known_families=min_known_families, candidate_arm=candidate_arm)
        balanced = reports[candidate_arm]
        # Audit is evidence about the local transfer only, not about memory identity.
        audit_clear = (balanced["audit"].get("events", 0) > 0
                       and balanced["audit"].get("consumed_without_transfer") == 0
                       and balanced["audit"].get("changes_outside_cue") == 0
                       and balanced["audit"].get("sum_error_max", math.inf) <= 1e-5)
        control_clear = reports["no_replay"]["replay_attempts"] == 0
        matched_wake = all(reports[a]["end_phase"] == "awake" for a in experiment_arms)
        positive = balanced["balance"].get("positive_captures", 0)
        status = ("INVALID_REPLAY_CONTROL" if not control_clear else
                  "INCONCLUSIVE_NO_NATURAL_WAKE" if not matched_wake else
                  "INCONCLUSIVE_NO_BALANCED_TRANSFER" if not positive else
                  "INVALID_TRANSFER_AUDIT" if not audit_clear else retention["status"])
    pressure_report = {}
    if native_pressure is not None:
        measured = [reports[a]["training_pressure"] for a in experiment_arms]
        matched = len({(m["receipt_sha256"], m["physical_ticks"]) for m in measured}) == 1
        weights_matched = len({m["native_trainable_weights_sha256"] for m in measured}) == 1
        overflow = any(m["overflow_observed"] for m in measured)
        scored = measured[0]["scored_records"] if matched else None
        if not matched or not weights_matched:
            status = "INCONCLUSIVE_UNMATCHED_NATIVE_TRAINING"
        elif not scored:
            status = "INCONCLUSIVE_NO_SCORED_PRESSURE"
        elif not overflow and _stress_plan is None:
            status = "INCONCLUSIVE_NO_QUEUE_PRESSURE"
        pressure_report = {"pressure_plan_sha256": _pressure_plan.sha256,
                           "matched_training_receipts_and_ticks": matched,
                           "matched_native_trainable_weights": weights_matched,
                           "queue_pressure_observed": overflow if _stress_plan is None else
                               any(r["any_overflow"] for r in stress["stage_matches"])}
    if _stress_plan is not None:
        # Initial matched training is strictly required. Subsequent
        # trajectories intentionally diverge, so log receipt/hash deltas
        # without requiring state equality after different sleep policies.
        # Negative observations are retained even on another failed gate.
        if status.startswith("INVALID_") or screen["status"].startswith("INVALID_"):
            status = screen["status"] if screen["status"].startswith("INVALID_") else status
        elif not stress["matched_initial_training"]:
            status = "INCONCLUSIVE_UNMATCHED_INITIAL_TRAINING"
        elif not stress["matched_all_stage_ticks"]:
            status = "INCONCLUSIVE_UNMATCHED_STAGE_TICKS"
        elif not all(r["all_scored"] for r in stress["stage_matches"]):
            status = "INCONCLUSIVE_NO_SCORED_STAGE"
        elif not any(r["any_overflow"] for r in stress["stage_matches"]):
            status = "INCONCLUSIVE_NO_QUEUE_PRESSURE"
        elif not screen["matched_natural_cycles"]:
            status = screen["status"]
        elif stress["profiles"]["homeostatic"]["first_protected_losses"]:
            status = "RETENTION_REGRESSION_OBSERVED"
        # All staged results are diagnostic, never release.
    return {"schema": ("ziwago.memory_stress.v1" if _stress_plan is not None
                       else "ziwago.memory_homeostasis.v1" if compare_homeostasis
                       else "ziwago.memory_resilience.v1" if compare_resilience
                       else "ziwago.memory_consolidation.v1"), "status": status,
            **({"cycle_screen": screen, "requested_cycles": cycles,
                "physical_ticks_per_cycle": sleep_ticks, "trained_task_baseline": train_baseline,
                "trained_task_recall": acquisition} if compare_homeostasis else {}),
            **({"stress": stress, "first_stage_pressure_sha256": _stress_plan.stages[0].sha256}
               if _stress_plan is not None else {}),
            **pressure_report,
            "evidence_kind": "native_disposable_rollback_verified",
            "panel_sha256": expected_panel_sha256, "anchor_sha256": anchor["runtime_sha256"],
            "panel_independence": "operator_declared_not_proven_by_digest",
            "baseline": baseline, "arms": reports, "retention": retention,
            "control_clear": control_clear, "matched_natural_wake": matched_wake,
            "balanced_transfer_audit_clear": audit_clear, "source_restored": True,
            **({"candidate_arm": candidate_arm} if compare_resilience else {}),
            "elapsed_seconds": time.monotonic()-started, "release_permitted": False}
