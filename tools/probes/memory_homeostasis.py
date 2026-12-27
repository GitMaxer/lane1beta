"""Wave46: five-arm fixed-budget multi-cycle native retention protocol.

This is an experimental screen, not proof of learned knowledge or release.
The pure screen describes supplied observations; only run_homeostasis_experiment
obtains them using the exact native disposable transaction.
"""
from __future__ import annotations

import math

from tools.probes.causal_context_atlas import _require
from tools.probes.memory_consolidation import ALLOCATION_ARMS, HOMEOSTASIS_ARMS, retention_screen


def natural_cycle(transitions, phase_ticks, end_phase):
    """Require a requested NREM entry and native NREM→REM→awake transitions.

    A time limit, forced wake, skipped REM or spontaneous re-entry at the
    fixed-budget endpoint is censored, not a completed cycle.
    """
    if end_phase != "awake" or any(phase_ticks.get(p, 0) <= 0 for p in ("nrem", "rem", "awake")):
        return False
    expected = (("awake", "nrem", "requested"), ("nrem", "rem", "natural"),
                ("rem", "awake", "natural"))
    if len(transitions) != len(expected):
        return False
    if tuple((p.get("from"), p.get("to"), p.get("provenance")) for p in transitions) != expected:
        return False
    if any(p.get("event") != "transition" for p in transitions):
        return False
    times = [p.get("time_ms") for p in transitions]
    return (all(type(t) in (float, int) and math.isfinite(t) and t >= 0 for t in times)
            and times[0] < times[1] < times[2])


def _audit_clear(row):
    audit = row["audit"]
    attempts = row["replay_attempts"]
    if not attempts:
        return audit.get("events", 0) == 0
    return (audit.get("events") == attempts
            and audit.get("consumed_without_transfer") == 0
            and audit.get("changes_outside_cue") == 0
            and 0 <= audit.get("sum_error_max", math.inf) <= 1e-5)


def screen_cycles(cases, baseline, arms, cycles, *, min_known_families=2, candidate_arm="homeostatic"):
    """Require matched natural cycles and assess *every* protected recall.

    A later recovered response cannot conceal earlier observed forgetting.
    Positive local transfer and actual controller intervention are required
    for a no-observed-forgetting screen, never sufficient for deployment.
    """
    _require(candidate_arm in ("homeostatic", "allocated"), "Unknown cycle candidate")
    expected_arms = ALLOCATION_ARMS if candidate_arm == "allocated" else HOMEOSTASIS_ARMS
    _require(type(cycles) is int and 1 <= cycles <= 4 and set(arms) == set(expected_arms),
             "Incomplete multi-cycle comparison")
    by_arm = {a: arms[a]["cycles"] for a in expected_arms}
    _require(all(0 < len(rows) <= cycles and
                 all(r["cycle"] == i+1 and type(r["natural_cycle"]) is bool and
                     type(r["physical_ticks"]) is int and r["physical_ticks"] > 0 and
                     type(r["replay_attempts"]) is int and r["replay_attempts"] >= 0
                     for i, r in enumerate(rows)) for rows in by_arm.values()),
             "Invalid cycle observations")
    budgets = {r["physical_ticks"] for rows in by_arm.values() for r in rows}
    _require(len(budgets) == 1, "Unmatched fixed physical cycle budget")
    matched = all(len(rows) == cycles and all(r["natural_cycle"] for r in rows)
                  for rows in by_arm.values())
    control_clear = all(r["replay_attempts"] == 0 for r in by_arm["no_replay"])
    audit_clear = all(_audit_clear(r) for a in expected_arms for r in by_arm[a])
    statuses = lambda rows: {k: v["status"] for k, v in rows.items()}
    retention = []
    for i in range(min(map(len, by_arm.values()))):
        if not all(rows[i]["natural_cycle"] for rows in by_arm.values()):
            break
        retention.append(retention_screen(
            cases, statuses(baseline), {a: statuses(by_arm[a][i]["recall"]) for a in expected_arms},
            candidate_arm=candidate_arm, min_known_families=min_known_families))
    candidate = by_arm[candidate_arm]
    controlled = all(
        r["homeostasis"].get("reasons", {}).get("scan", 0) == r["qualification"].get("scans", 0)
        and r["homeostasis"].get("checks", 0) == sum(r["homeostasis"].get("reasons", {}).values())
        for r in candidate)
    holds = sum(r["homeostasis"].get("reasons", {}).get(k, 0)
                for r in candidate for k in ("energy_hold", "cadence_hold", "no_addressed_receipts"))
    # "no addressed receipts" is also a hold, but Wave45 would have found
    # no eligible addressed record. It cannot alone establish a causal
    # energy/pressure intervention.
    energy_or_cadence_holds = sum(r["homeostasis"].get("reasons", {}).get(k, 0)
                                 for r in candidate for k in ("energy_hold", "cadence_hold"))
    positive = all(sum(r["balance"].get("positive_captures", 0) for r in by_arm[a]) > 0
                   for a in ("resilient", candidate_arm))
    observed = [r["status"] for r in retention]
    if not control_clear:
        status = "INVALID_REPLAY_CONTROL"
    elif not controlled:
        status = "INVALID_HOMEOSTASIS_ACCOUNTING"
    elif not audit_clear:
        status = "INVALID_TRANSFER_AUDIT"
    elif not matched:
        status = "INCONCLUSIVE_INCOMPLETE_NATURAL_CYCLES"
    elif "RETENTION_REGRESSION" in observed:
        status = "RETENTION_REGRESSION"
    elif any(s.startswith("INCONCLUSIVE") for s in observed):
        status = next(s for s in observed if s.startswith("INCONCLUSIVE"))
    elif not positive:
        status = "INCONCLUSIVE_NO_MATCHED_POSITIVE_TRANSFER"
    elif not energy_or_cadence_holds:
        status = "INCONCLUSIVE_NO_HOMEOSTATIC_INTERVENTION"
    elif candidate_arm == "allocated" and not any(
            r.get("stage_training", {}).get("allocation_reservations", 0) > 0 for r in candidate):
        status = "INCONCLUSIVE_NO_ALLOCATION_INTERVENTION"
    else:
        status = "NO_OBSERVED_" + candidate_arm.upper() + "_FORGETTING"
    return {"status": status, "retention": retention, "control_clear": control_clear,
            "matched_natural_cycles": matched, "transfer_audit_clear": audit_clear,
            "homeostasis_accounting_clear": controlled,
            "hold_checks": holds, "energy_or_cadence_hold_checks": energy_or_cadence_holds,
            "matched_positive_transfer": positive, "release_permitted": False}


def run_homeostasis_experiment(core, corpus, keys, panel, *,
                               expected_corpus_sha256, expected_panel_sha256,
                               anchor_path, anchor_receipt, disposable=False,
                               capacity=8, max_training_ticks=4096,
                               sleep_ticks=4096, cycles=2, max_seconds=1800., **limits):
    """Matched awake train pressure once, then 1–4 fixed-budget natural cycles.

    Same pre-sleep native weight hashes, receipts and physical clocks. The
    protected panel is observed at baseline and after each cycle; it never
    steers the controller or is used for training. No release or export.
    Run exclusively on a disposable checkpoint with external hard limits.
    """
    from tools.probes.memory_resilience import prepare_pressure
    from tools.probes.memory_consolidation import run_experiment
    _require(disposable is True, "Explicit disposable recipient required")
    _require(type(capacity) is int and 1 <= capacity <= 128 and
             type(max_training_ticks) is int and 1 <= max_training_ticks <= 8192,
             "Invalid capacity or training tick budget")
    plan = prepare_pressure(corpus, keys, expected_corpus_sha256=expected_corpus_sha256)
    return run_experiment(
        core, panel, expected_panel_sha256=expected_panel_sha256,
        anchor_path=anchor_path, anchor_receipt=anchor_receipt, disposable=True,
        sleep_ticks=sleep_ticks, max_seconds=max_seconds, cycles=cycles,
        compare_resilience=True, compare_homeostasis=True,
        _pressure_plan=plan, _pressure_capacity=capacity,
        _max_training_ticks=max_training_ticks, **limits)


def summarize_acquisition(baseline, arms):
    """Report trained-task acquisition and persistence, not unseen accuracy."""
    keys = set(baseline)
    status = lambda x: x["status"]
    _require(bool(keys) and set(arms) == set(HOMEOSTASIS_ARMS), "Incomplete trained-task panel")
    known = {k for k in keys if status(baseline[k]) == "correct"}
    result = {}
    for arm, row in arms.items():
        after = row["train_recall_after_pressure"]
        _require(set(after) == keys, "Missing trained-task recall")
        # Only an observed incorrect baseline followed by correct native
        # decoding qualifies as acquisition; unavailable is not incorrect.
        acquired = {k for k in keys if status(baseline[k]) == "incorrect"
                    and status(after[k]) == "correct"}
        after_cycles = []
        for cycle in row["cycles"]:
            recall = cycle["train_recall"]
            _require(set(recall) == keys, "Missing cycle trained-task recall")
            after_cycles.append({
                "cycle": cycle["cycle"],
                "acquired_then_retained": sorted(k for k in acquired if status(recall[k]) == "correct"),
                "acquired_then_forgotten": sorted(k for k in acquired if status(recall[k]) == "incorrect"),
                "acquired_but_unavailable": sorted(k for k in acquired if status(recall[k]) == "unavailable"),
                "correct": sorted(k for k in keys if status(recall[k]) == "correct"),
            })
        result[arm] = {"baseline_known": sorted(known), "acquired_after_pressure": sorted(acquired),
                       "cycles": after_cycles}
    return result
