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


def retention_screen(cases, baseline, arms, *, min_known_families=2):
    """No average can hide forgetting one previously correct case.

    Inputs are observations, not proof of their provenance; only run_experiment
    captures them and verifies rollback. A missing observation never passes.
    """
    _require(type(min_known_families) is int and min_known_families > 0,
             "Invalid known-family floor")
    keys = {c.case_id for c in cases}
    _require(len(keys) == len(cases) and bool(keys) and set(arms) == set(ARMS),
             "Incomplete retention comparison")
    for mapping in (baseline, *(arms[a] for a in ARMS)):
        _require(set(mapping) == keys and all(v in RECALL_STATES for v in mapping.values()),
                 "Missing or invalid matched recall observation")
    known = {k for k, v in baseline.items() if v == "correct"}
    families = {c.family_id for c in cases if c.case_id in known}
    results = {}
    for arm in ARMS:
        observations = arms[arm]
        results[arm] = {
            "retained": sorted(k for k in known if observations[k] == "correct"),
            "forgotten": sorted(k for k in known if observations[k] == "incorrect"),
            "unavailable": sorted(k for k in known if observations[k] == "unavailable"),
            "new_correct": sorted(k for k in keys-known if observations[k] == "correct"),
        }
    if len(families) < min_known_families:
        status = "INCONCLUSIVE_BASELINE"
    elif any(results[a]["unavailable"] for a in ARMS):
        status = "INCONCLUSIVE_MISSING_RECALL"
    elif results["no_replay"]["forgotten"]:
        status = "INCONCLUSIVE_CONTROL_REGRESSION"
    elif results["balanced"]["forgotten"]:
        status = "RETENTION_REGRESSION"
    else:
        status = "NO_OBSERVED_BALANCED_FORGETTING"
    return {"status": status, "baseline_known_cases": sorted(known),
            "baseline_known_families": sorted(families), "arms": results,
            "release_permitted": False}


class _RollbackArm(Exception):
    """Sentinel to exit the repository's full checkpoint transaction."""


def run_experiment(core, cases, *, expected_panel_sha256, anchor_path, anchor_receipt,
                   disposable=False, sleep_ticks=128, max_cases=8, max_tokens=16,
                   max_prompt_tokens=64, min_known_families=2, max_seconds=300.):
    """Three matched fixed-tick trajectories; naturally wake or abstain.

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
    finally:
        assert_current(core, anchor_receipt)

    def panel():
        rows = {}
        for case in cases:
            check_time()
            if not core.chemistry.is_awake:
                rows[case.case_id] = {"status": "unavailable", "reason": "not_awake", "physical_ticks": 0}
                continue
            with core.evaluation_context(strict_content=True):
                tick = int(core.chemistry.tick)
                out = core.pure_neural_generate_response(
                    case.prompt, max_tokens=max_tokens, use_ngrams=False,
                    enable_active_inference=False, release_adaptation=False)
                ticks = int(core.chemistry.tick) - tick
                state = (classify_recall(out, accepted[case.case_id], eos)
                         if ticks > 0 else "unavailable")
                rows[case.case_id] = {
                    "status": state, "physical_ticks": ticks,
                    "response": out.get("pure_weight_generated_response"),
                    "finish_reason": out.get("generation_finish_reason"),
                    "surface_ids": out.get("selected_surface_token_ids"),
                    "decoder_ids": out.get("selected_decoder_decision_token_ids"),
                }
            check_time()
        return rows

    try:
        baseline = panel()
    finally:
        assert_current(core, anchor_receipt)

    reports = {}
    for arm in ARMS:
        check_time()
        assert_current(core, anchor_receipt)
        try:
            with _checkpoint_restore_transaction(core):
                life, chem = core.life, core.chemistry
                life.cfg.replay_qualification_enabled = True
                life.cfg.replay_balanced_enabled = arm == "balanced"
                life.cfg.replay_audit_enabled = True
                life.cfg.validate_controls()
                life.sleep_report = {}
                start, before_queue, before_events = int(chem.tick), len(life.replay), life.replay_events
                if arm == "no_replay":
                    # Suppress only the cortical tagged queue selector for the
                    # fixed budget; other physiology/replay paths stay native.
                    life.last_replay_ms = chem.time_ms + (sleep_ticks + 1) * 2.
                chem.request_sleep()
                phases = Counter()
                cue = torch.zeros(life.n_input, device=core.moe_cortex.columns[0].w_ff.w_fast.device)
                for _ in range(sleep_ticks):
                    check_time()
                    life.tick(core, cue)
                    phases[chem.phase] += 1
                _require(int(chem.tick) - start == sleep_ticks, "Unmatched native physical tick budget")
                report = life.sleep_report
                tagged = report.get("cortical_tagged_replay", {})
                capture = report.get("cortical_tagged_replay_audit", {})
                locators = tagged.get("locators", [])
                known_events = {r["event_id"] for r in locators
                                if r.get("status") == "present" and isinstance(r.get("event_id"), str)
                                and r.get("applied_transfer_l1", 0) > 0}
                reports[arm] = {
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
                    "recall": panel(),
                }
                raise _RollbackArm()
        except _RollbackArm:
            pass
        finally:
            assert_current(core, anchor_receipt)
    check_time()
    statuses = lambda rows: {k: v["status"] for k, v in rows.items()}
    retention = retention_screen(cases, statuses(baseline),
                                 {a: statuses(reports[a]["recall"]) for a in ARMS},
                                 min_known_families=min_known_families)
    balanced = reports["balanced"]
    # Audit is evidence about the local transfer only, not about memory identity.
    audit_clear = (balanced["audit"].get("events", 0) > 0
                   and balanced["audit"].get("consumed_without_transfer") == 0
                   and balanced["audit"].get("changes_outside_cue") == 0
                   and balanced["audit"].get("sum_error_max", math.inf) <= 1e-5)
    control_clear = reports["no_replay"]["replay_attempts"] == 0
    matched_wake = all(reports[a]["end_phase"] == "awake" for a in ARMS)
    positive = balanced["balance"].get("positive_captures", 0)
    status = ("INVALID_REPLAY_CONTROL" if not control_clear else
              "INCONCLUSIVE_NO_NATURAL_WAKE" if not matched_wake else
              "INCONCLUSIVE_NO_BALANCED_TRANSFER" if not positive else
              "INVALID_TRANSFER_AUDIT" if not audit_clear else retention["status"])
    return {"schema": "ziwago.memory_consolidation.v1", "status": status,
            "evidence_kind": "native_disposable_rollback_verified",
            "panel_sha256": expected_panel_sha256, "anchor_sha256": anchor["runtime_sha256"],
            "panel_independence": "operator_declared_not_proven_by_digest",
            "baseline": baseline, "arms": reports, "retention": retention,
            "control_clear": control_clear, "matched_natural_wake": matched_wake,
            "balanced_transfer_audit_clear": audit_clear, "source_restored": True,
            "elapsed_seconds": time.monotonic()-started, "release_permitted": False}
