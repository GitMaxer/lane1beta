"""Wave47: preregistered sequential native training / sleep stress protocol.

Only exact observed native free recall establishes a known item. Missing
observations are censored, not counted as either forgetting or retention.
No deployment, automatic reprioritization, or checkpoint writes.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

from tools.probes.causal_context_atlas import _digest, _require
from tools.probes.memory_consolidation import ALLOCATION_ARMS, HOMEOSTASIS_ARMS, RECALL_STATES
from tools.probes.memory_resilience import PressurePlan, prepare_pressure


@dataclass(frozen=True)
class StressPlan:
    combined: PressurePlan
    stages: tuple[PressurePlan, ...]

    @property
    def sha256(self):
        return _digest(asdict(self))


def prepare_stress(corpus, stages, *, expected_corpus_sha256):
    """Pin ordered disjoint train keys AND connected families per stage.

    Reuse Wave45 validation for the entire schedule, not merely each stage.
    Total budget: 16 pairs / 128 scored positions. No stage is selected
    from its measured outcome and no dev/reserve key enters training.
    """
    stages = tuple(tuple(keys) for keys in stages)
    _require(2 <= len(stages) <= 4 and all(len(keys) >= 2 for keys in stages),
             "Declare 2–4 stages of at least two unique train keys")
    all_keys = tuple(k for stage in stages for k in stage)
    combined = prepare_pressure(corpus, all_keys, expected_corpus_sha256=expected_corpus_sha256)
    plans = []
    offset = 0
    families = set()
    for keys in stages:
        pairs = combined.pairs[offset:offset+len(keys)]
        offset += len(keys)
        stage_families = {p.family_id for p in pairs}
        _require(not (families & stage_families), "Connected train family crosses stress stages")
        families.update(stage_families)
        plans.append(PressurePlan(combined.corpus_sha256, combined.tokenizer_sha256, pairs))
    return StressPlan(combined, tuple(plans))


def _status_rows(rows, keys):
    _require(set(rows) == set(keys) and all(isinstance(r, dict) and
             r.get("status") in RECALL_STATES for r in rows.values()),
             "Missing or invalid native recall observation")
    return {k: v["status"] for k, v in rows.items()}


def _transition(before, after):
    """Only known correct items are at risk; unavailable is not loss."""
    known = {k for k, v in before.items() if v == "correct"}
    return {
        "known": sorted(known),
        "retained": sorted(k for k in known if after[k] == "correct"),
        "forgotten": sorted(k for k in known if after[k] == "incorrect"),
        "unavailable": sorted(k for k in known if after[k] == "unavailable"),
        "acquired": sorted(k for k in before if before[k] == "incorrect" and after[k] == "correct"),
    }


def stress_profile(plan, cases, baseline, train_baseline, arms, *, candidate_arm="homeostatic"):
    """Describe protected and acquired train-task recall across stage boundaries.

    The initial training hashes are matched before any treatment. Later
    hashes/receipts may legitimately differ as a consequence of prior sleep.
    Require the same declared stage/physical tick budget; expose later
    differences without pretending to match counterfactual internal states.
    """
    _require(candidate_arm in ("homeostatic", "allocated"), "Unknown stress candidate")
    expected_arms = ALLOCATION_ARMS if candidate_arm == "allocated" else HOMEOSTASIS_ARMS
    _require(type(plan) is StressPlan and set(arms) == set(expected_arms),
             "Incomplete staged native comparison")
    _require(all(0 < len(row["cycles"]) <= len(plan.stages) for row in arms.values()),
             "Invalid number of observed stress stages")
    train_keys = [p.key for p in plan.combined.pairs]
    protected_keys = [c.case_id for c in cases]
    baseline_status = _status_rows(baseline, protected_keys)
    train_base = _status_rows(train_baseline, train_keys)
    profiles = {}
    stage_matches = []
    for i, stage in enumerate(plan.stages):
        rows = [arms[a]["cycles"][i] for a in expected_arms if len(arms[a]["cycles"]) > i]
        for r in rows:
            p = r["stage_training"]
            _require(p["plan_sha256"] == stage.sha256 and
                     [q["key"] for q in p["pair_receipts"]] == [t.key for t in stage.pairs] and
                     type(p["physical_ticks"]) is int and p["physical_ticks"] >= 0,
                     "Stage receipts do not match preregistered schedule")
        complete = len(rows) == len(expected_arms)
        stage_matches.append({
            "stage": i+1, "observed_arms": len(rows),
            "matched_ticks": complete and len({r["stage_training"]["physical_ticks"] for r in rows}) == 1,
            "matched_receipts": complete and len({r["stage_training"]["receipt_sha256"] for r in rows}) == 1,
            "matched_trainable_weights": complete and len({r["stage_training"]["native_trainable_weights_sha256"] for r in rows}) == 1,
            "all_scored": complete and all(r["stage_training"]["scored_records"] > 0 for r in rows),
            "any_overflow": any(r["stage_training"]["overflow_observed"] for r in rows),
        })
    for arm, row in arms.items():
        prev_protected, prev_train = baseline_status, train_base
        ever_acquired = set()
        seen = set()
        profile = []
        first_losses, first_acquired_losses = {}, {}
        for i, r in enumerate(row["cycles"]):
            stage = plan.stages[i]
            current = {p.key for p in stage.pairs}
            before = _status_rows(r["train_recall_before_pressure"], train_keys)
            after = _status_rows(r["train_recall_after_pressure"], train_keys)
            asleep = _status_rows(r["train_recall"], train_keys)
            protected_after = _status_rows(r["protected_after_pressure"], protected_keys)
            protected_sleep = _status_rows(r["recall"], protected_keys)
            # Known earlier taught tasks only, before this stage (not future
            # tasks or items first guessed after this stage).
            prior = {k: before[k] for k in seen}
            acquired = {k for k in current if before[k] == "incorrect" and after[k] == "correct"}
            ever_acquired.update(acquired)
            seen.update(current)
            protected_awake = _transition(baseline_status, protected_after)
            protected_nrem = _transition(baseline_status, protected_sleep)
            previous_training = _transition(prior, {k: after[k] for k in prior})
            previously_acquired_before = {k: before[k] for k in ever_acquired if k not in current}
            acquired_loss = _transition(previously_acquired_before, {k: after[k] for k in previously_acquired_before})
            # Longitudinal loss remains visible even if a later stage recovers.
            for phase, protected in (("after_training", protected_awake), ("after_sleep", protected_nrem)):
                for key in protected["forgotten"]:
                    first_losses.setdefault(key, {"stage": i+1, "phase": phase})
            for key in acquired_loss["forgotten"]:
                first_acquired_losses.setdefault(key, {"stage": i+1, "phase": "after_training"})
            for key in ever_acquired:
                if asleep[key] == "incorrect":
                    first_acquired_losses.setdefault(key, {"stage": i+1, "phase": "after_sleep"})
            profile.append({
                "stage": i+1, "protected_after_training": protected_awake,
                "protected_after_sleep": protected_nrem,
                "protected_since_last_wake": _transition(prev_protected, protected_after),
                "earlier_train_tasks_after_training": previous_training,
                "earlier_acquired_tasks_after_training": acquired_loss,
                "newly_acquired_this_stage": sorted(acquired),
                "seen_tasks_after_sleep": _transition({k: after[k] for k in seen},
                                                        {k: asleep[k] for k in seen}),
                "ever_acquired_correct_after_sleep": sorted(k for k in ever_acquired if asleep[k] == "correct"),
                "ever_acquired_incorrect_after_sleep": sorted(k for k in ever_acquired if asleep[k] == "incorrect"),
                "ever_acquired_unavailable_after_sleep": sorted(k for k in ever_acquired if asleep[k] == "unavailable"),
                "recall_between_boundaries_matched": before == prev_train,
            })
            prev_protected, prev_train = protected_sleep, asleep
        profiles[arm] = {"stages": profile, "first_protected_losses": first_losses,
                         "first_acquired_losses": first_acquired_losses,
                         "ever_acquired_train_keys": sorted(ever_acquired)}
    initial = stage_matches[0]
    initial_matched = all(initial[k] for k in ("matched_ticks", "matched_receipts", "matched_trainable_weights"))
    all_ticks = all(r["matched_ticks"] for r in stage_matches)
    missing_intermediate = any(r["protected_after_training"]["unavailable"]
                               for p in profiles.values() for r in p["stages"])
    candidate = profiles[candidate_arm]
    missing_acquired = any(r["earlier_acquired_tasks_after_training"]["unavailable"]
                           or r["ever_acquired_unavailable_after_sleep"]
                           for r in candidate["stages"])
    return {
        "missing_intermediate_protected_recall": missing_intermediate,
        "missing_candidate_acquired_recall": missing_acquired,
        "schedule_sha256": plan.sha256, "stage_matches": stage_matches,
        "matched_initial_training": initial_matched, "matched_all_stage_ticks": all_ticks,
        "protected_known_at_baseline": sorted(k for k, v in baseline_status.items() if v == "correct"),
        "profiles": profiles, "release_permitted": False,
    }


def stress_status(cycle_screen, profile, *, candidate_arm="homeostatic"):
    """Fail closed for intermediate evidence; observed loss is not causation."""
    status = cycle_screen["status"]
    if status.startswith("INVALID_"):
        return status
    if not profile["matched_initial_training"]:
        return "INCONCLUSIVE_UNMATCHED_INITIAL_TRAINING"
    if not cycle_screen["matched_natural_cycles"]:
        return status
    if not profile["matched_all_stage_ticks"]:
        return "INCONCLUSIVE_UNMATCHED_STAGE_TICKS"
    if not all(r["all_scored"] for r in profile["stage_matches"]):
        return "INCONCLUSIVE_NO_SCORED_STAGE"
    if not any(r["any_overflow"] for r in profile["stage_matches"]):
        return "INCONCLUSIVE_NO_QUEUE_PRESSURE"
    candidate = profile["profiles"][candidate_arm]
    if candidate["first_protected_losses"] or candidate["first_acquired_losses"]:
        return "RETENTION_REGRESSION_OBSERVED"
    if profile["missing_intermediate_protected_recall"]:
        return "INCONCLUSIVE_MISSING_INTERMEDIATE_RECALL"
    if profile["profiles"]["no_replay"]["first_protected_losses"]:
        return "INCONCLUSIVE_CONTROL_REGRESSION"
    if profile["missing_candidate_acquired_recall"]:
        return "INCONCLUSIVE_MISSING_ACQUIRED_RECALL"
    return status


def run_stress_experiment(core, corpus, stages, panel, *,
                          expected_corpus_sha256, expected_panel_sha256,
                          anchor_path, anchor_receipt, disposable=False,
                          capacity=8, max_training_ticks=4096,
                          sleep_ticks=4096, max_seconds=1800., **limits):
    """Train a different pinned block before each native sleep cycle."""
    from tools.probes.memory_consolidation import run_experiment
    _require(disposable is True, "Explicit disposable recipient required")
    _require(type(capacity) is int and 1 <= capacity <= 128 and
             type(max_training_ticks) is int and 1 <= max_training_ticks <= 8192,
             "Invalid capacity or training tick budget")
    plan = prepare_stress(corpus, stages, expected_corpus_sha256=expected_corpus_sha256)
    return run_experiment(
        core, panel, expected_panel_sha256=expected_panel_sha256,
        anchor_path=anchor_path, anchor_receipt=anchor_receipt, disposable=True,
        sleep_ticks=sleep_ticks, max_seconds=max_seconds, cycles=len(plan.stages),
        compare_resilience=True, compare_homeostasis=True,
        _pressure_plan=plan.combined, _pressure_capacity=capacity,
        _max_training_ticks=max_training_ticks, _stress_plan=plan, **limits)


def run_allocation_experiment(core, corpus, stages, panel, **limits):
    """Wave48 six-arm native stress protocol; only the sixth arm enables allocation."""
    return run_stress_experiment(core, corpus, stages, panel, compare_allocation=True, **limits)
