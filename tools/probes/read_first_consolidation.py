"""Wave53: native read-first teaching and exact-anchor retention experiment.

This is opt-in laboratory code. Teacher targets never enter free generation
or query preparation. No new episode, forced spike, replay entry or decoder
score is fabricated. Every laboratory branch is rolled back.
"""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

from tools.probes.causal_context_atlas import _require
from tools.probes.memory_homeostasis import natural_cycle
from ziwago.organism.token_balance import token_training_scope
from ziwago.cognition.language.episodic_credit import credit_control


FACTOR_ARMS = {
    "reward_before_plastic": (False, True),
    "reward_before_read": (False, False),
    "reward_after_plastic": (True, True),
    "reward_after_read": (True, False),
}


def retention_delta(before, after):
    """Keep exact recollection, onset, unavailable and forgetting distinct."""
    _require(set(before) == set(after), "Unmatched retention cases")
    result = {}
    for split in ("train", "protected"):
        keys = [k for k, r in before.items() if r["split"] == split]
        _require(all(after[k]["split"] == split and
                     before[k]["expected_onsets"] == after[k]["expected_onsets"]
                     for k in keys), "Changed pinned retention case")
        def onset(row):
            first = row.get("first") or {}
            selected = first.get("selected_id")
            if first.get("eventful") is not True or selected is None:
                return "unavailable"
            return "correct" if selected in row["expected_onsets"] else "incorrect"
        known = [k for k in keys if before[k]["status"] == "correct"]
        retained = [k for k in known if after[k]["status"] == "correct"]
        result[split] = {
            "cases": len(keys), "known_before": known, "retained": retained,
            "lost_or_unavailable": [k for k in known if k not in retained],
            "retention_rate": len(retained)/len(known) if known else None,
            "newly_correct": [k for k in keys if k not in known and after[k]["status"] == "correct"],
            "exact_before": dict(Counter(before[k]["status"] for k in keys)),
            "exact_after": dict(Counter(after[k]["status"] for k in keys)),
            "onset_before": dict(Counter(onset(before[k]) for k in keys)),
            "onset_after": dict(Counter(onset(after[k]) for k in keys)),
            "onset_lost": [k for k in keys if onset(before[k]) == "correct" and onset(after[k]) != "correct"],
        }
    _require(sum(r["cases"] for r in result.values()) == len(before), "Unknown retention split")
    return result


class _RollbackReadFirst(Exception):
    pass


@contextmanager
def _branch(core):
    from ziwago.organism.flat import _checkpoint_restore_transaction
    from ziwago.organism.native_slot_bundle import export_native_bundle
    initial = export_native_bundle(core)["export_sha256"]
    try:
        with _checkpoint_restore_transaction(core):
            yield initial
            raise _RollbackReadFirst()
    except _RollbackReadFirst:
        pass
    finally:
        _require(export_native_bundle(core)["export_sha256"] == initial,
                 "Read-first branch did not restore its exact native before-image")


def native_onset_lesson(core, pair, *, reward_after, prep_plastic, contrast, enqueue,
                        max_ticks, recovery_extra_windows):
    """One actual SLL event lesson; reward timing and retrieval plasticity independent."""
    _require(all(type(b) is bool for b in (reward_after, prep_plastic, contrast, enqueue)),
             "Explicit boolean native lesson controls required")
    from ziwago.organism.trainer_handoff import data_sha256, _quiescent
    from ziwago.organism.native_slot_bundle import _inventory
    life, chem = core.life, core.chemistry
    _require(chem.is_awake and chem.phase == "awake" and core.learning_enabled
             and life.learning_enabled and not life.training_active,
             "Awake paused learning-capable native organism required")
    clock, replays, phases = int(chem.tick), life.replay_events, len(chem.phase_events)
    before = data_sha256(_inventory(core)[0])
    def hippo_weights():
        return data_sha256(life.hippo.episodic.w_dg_ca3)
    hippo_before = hippo_weights()
    with token_training_scope(core, max_ticks=max_ticks, balance=False,
                              episodic_contrast=contrast) as scope:
        life.training_active = True
        try:
            if not reward_after:
                rpe = life.training_reward(core, pair.quality_reward_hint)
            # Stimulus ONLY. No target, answer, foil, or protected case.
            prompt = core.decode_tokens(pair.stimulus_ids).strip()
            raw = core.compute_stimulus_vec64(pair.stimulus_ids)
            q, poles, _ = core._prepare_language_query(prompt, raw, fast=True,
                hippocampal_learning_override=prep_plastic,
                query_preparation_mode="role_address_theta")
            q = core._decoder_query(q, poles)
            votes, direct = core._episodic_language_votes(q, [])
            diagnostics = deepcopy(core._last_pool_c_meta["retrieval_diagnostics"])
            prep_ticks, hippo_after = scope.executed_ticks, hippo_weights()
            if reward_after:
                rpe = life.training_reward(core, pair.quality_reward_hint)
            # Only the teacher stage obtains the target. No hippocampal
            # writing during the cortical prediction, no new episode store.
            target = pair.response_ids[0]
            control = credit_control(target, core.eos_token_id, votes, diagnostics, enabled=contrast)
            eligibility = credit_control(target, core.eos_token_id, votes, diagnostics, enabled=True)
            components, out, _, ids = core._language_token_components(
                q, [], 0, cortical_learning=True, hippocampal_learning=False,
                episodic_votes=votes, mesh_recovery_extra_windows=recovery_extra_windows)
            pre_score, pre_input = data_sha256(components["spiking"]), data_sha256(out.presented_input)
            gain = core._language_learning_gain()
            update = core.spiking_language_loop.learn(out, target, ids, task_modulation=gain,
                modulators=core.modulator_bundle(),
                **({"contrastive_fraction": control["requested_fraction"]}
                   if control["requested_fraction"] > 0 else {}))
            cue, receipt = core._language_credit_receipt(core._training_pair_id(pair), [], target, q,
                out, update, address=getattr(pair, "event_address", None), episode_end=False)
            native = update.get("wave52_contrastive_credit")
            if control["requested_fraction"] > 0 and receipt["loss_status"] == "scored":
                _require(native is not None, "Missing native contrast receipt")
            if native and native["applied_fraction"] > 0:
                _require(contrast and native["foil_token_id"] == receipt["predicted_before_update"]
                         and native["target_credit_before"] == native["target_credit_after"]
                         and abs(native["negative_mass_before"]-native["negative_mass_after"]) <= 1e-5,
                         "Native contrast credit conservation failure")
            previous_queue = tuple(life.replay)
            if enqueue:
                # Native admission reads the CURRENT physical afferents and
                # consumes the same verified prediction receipt as standard training.
                stored = life.record_credit(core, cue, out, receipt["loss"],
                    learning_receipt=receipt, store_hippocampus=False)
                _require(not stored, "Read-first lesson unexpectedly stored a new episode")
            admitted = any(not any(r is old for old in previous_queue)
                           and r.get("learning_receipt") == receipt for r in life.replay)
            _require(not admitted or (enqueue and receipt["loss_status"] == "scored"),
                     "Replay admission lacked a scored current event")
            query, = scope.query_rows
            result = {"reward_after": reward_after, "prep_plastic": prep_plastic,
                "contrast_enabled": contrast, "query": query, "direct_status": direct,
                "eligibility": eligibility, "contrast": control, "native_credit": native,
                "hippo_dg_ca3_before": hippo_before, "hippo_dg_ca3_after_prep": hippo_after,
                "teacher_receipt": receipt, "query_ticks": prep_ticks, "ticks": scope.executed_ticks,
                "score_sha256": pre_score, "input_sha256": pre_input, "gain": gain, "rpe": rpe,
                "initial_weights_sha256": before,
                "final_weights_sha256": data_sha256(_inventory(core)[0]),
                "projector_delta_norm": update.get("readout_applied_delta_norm"),
                "mesh_update_norm": update.get("mesh_update_norm"),
                "event_credit_ticks": update.get("mesh_credit_event_ticks"),
                "queue_before": len(previous_queue), "queue_after": len(life.replay),
                "replay_admitted": admitted}
        finally:
            life.training_active = False
    _quiescent(core)
    _require(int(chem.tick)-clock == result["ticks"] and chem.is_awake
             and life.replay_events == replays and len(chem.phase_events) == phases,
             "Read-first lesson left its awake native clock regime")
    return result


def _retention_wait(core, *, sleep, ticks, check_time):
    import torch
    from ziwago.organism.trainer_handoff import data_sha256, _quiescent
    from ziwago.organism.native_slot_bundle import _inventory
    life, chem = core.life, core.chemistry
    start, phase_start, replays = int(chem.tick), len(chem.phase_events), life.replay_events
    queue_before = len(life.replay)
    before = data_sha256(_inventory(core)[0])
    life.sleep_report = {}
    if sleep:
        chem.request_sleep()
    phases = Counter()
    cue = torch.zeros(life.n_input, device=core.moe_cortex.columns[0].w_ff.w_fast.device)
    for _ in range(ticks):
        check_time()
        life.tick(core, cue)
        phases[chem.phase] += 1
    _quiescent(core)
    _require(int(chem.tick)-start == ticks, "Unmatched retention physical clock")
    transitions = [dict(p) for p in chem.phase_events[phase_start:]]
    attempts = life.replay_events - replays
    report = deepcopy(life.sleep_report)
    return {"sleep_requested": sleep, "ticks": ticks, "phase_ticks": dict(phases),
        "phase_transitions": transitions, "end_phase": chem.phase,
        "natural_cycle": natural_cycle(transitions, phases, chem.phase),
        "awake_control_valid": not sleep and phases == {"awake": ticks} and not transitions and attempts == 0,
        "queue_before": queue_before, "queue_after": len(life.replay), "replay_attempts": attempts,
        "tagged_replay": report.get("cortical_tagged_replay", {}),
        "replay_audit": report.get("cortical_tagged_replay_audit", {}),
        "initial_weights_sha256": before, "final_weights_sha256": data_sha256(_inventory(core)[0])}


def run_read_first(core, pairs, keys, baseline, *, measure, check_time, max_ticks,
                   recovery_extra_windows, rounds=3, retention_ticks=8):
    """Factorial + repeated paired onset lessons + matched native wait/sleep.

    This is called only inside the exact anchor transaction in context_learning.
    Any physical budget exhaustion aborts the enclosing experiment.
    """
    _require(type(rounds) is int and 1 <= rounds <= 4 and type(retention_ticks) is int
             and 1 <= retention_ticks <= 4096 and type(max_ticks) is int and max_ticks > 0,
             "Invalid read-first physical experiment budget")
    _require(len(pairs) == len(keys) >= 2 and len(set(keys)) == len(keys), "Unmatched pinned lesson cases")
    from ziwago.organism.native_slot_bundle import export_native_bundle
    learned = export_native_bundle(core)["export_sha256"]
    spent = 0
    def lesson(pair, **controls):
        nonlocal spent
        check_time()
        _require(spent < max_ticks, "Read-first physical budget exhausted")
        row = native_onset_lesson(core, pair, max_ticks=max_ticks-spent,
            recovery_extra_windows=recovery_extra_windows, **controls)
        spent += row["ticks"]
        return row
    factors = {}
    for key, pair in zip(keys, pairs, strict=True):
        factors[key] = {}
        for arm, (after, plastic) in FACTOR_ARMS.items():
            with _branch(core):
                factors[key][arm] = lesson(pair, reward_after=after, prep_plastic=plastic,
                                           contrast=False, enqueue=False)
        _require(len({r["initial_weights_sha256"] for r in factors[key].values()}) == 1,
                 "Factor arms have unmatched learned weights")
    sequences = {}
    for enabled in (False, True):
        label = "contrast" if enabled else "native"
        with _branch(core) as branch_start:
            lessons, evaluations = [], []
            for epoch in range(rounds):
                for key, pair in zip(keys, pairs, strict=True):
                    row = lesson(pair, reward_after=True, prep_plastic=False, contrast=enabled, enqueue=True)
                    lessons.append({"key": key, "round": epoch, **row})
                recall = measure("role_address_theta")
                evaluations.append({"round": epoch, "recall": recall,
                                    "delta_from_baseline": retention_delta(baseline, recall)})
            trained = evaluations[-1]["recall"]
            waits = {}
            for sleep in (False, True):
                _require(spent + retention_ticks <= max_ticks, "Read-first retention budget exhausted")
                with _branch(core) as wait_start:
                    row = _retention_wait(core, sleep=sleep, ticks=retention_ticks, check_time=check_time)
                    spent += retention_ticks
                    # Never force an incomplete sleep trial awake to obtain a score.
                    recall = measure("role_address_theta") if row["end_phase"] == "awake" else None
                    waits["sleep" if sleep else "awake_hold"] = {**row, "start_sha256": wait_start,
                        "recall": recall, "delta_from_trained": retention_delta(trained, recall) if recall else None}
            _require(waits["sleep"]["start_sha256"] == waits["awake_hold"]["start_sha256"],
                     "Retention branches lack exact matched before-image")
            sequences[label] = {"start_sha256": branch_start, "lessons": lessons,
                "training_ticks": sum(r["ticks"] for r in lessons), "rounds": evaluations, "retention": waits}
    a,b = sequences["native"],sequences["contrast"]
    _require(a["start_sha256"] == b["start_sha256"] == learned, "Unmatched read-first learned source")
    _require([(r["key"], r["round"], r["teacher_receipt"]["target_token_id"]) for r in a["lessons"]]
             == [(r["key"], r["round"], r["teacher_receipt"]["target_token_id"]) for r in b["lessons"]],
             "Unmatched read-first lesson schedule")
    _require(export_native_bundle(core)["export_sha256"] == learned, "Read-first source changed")
    return {"protocol": "read_first_onset_native_retention", "source_restored": True,
        "initial_learned_sha256": learned, "total_physical_ticks": spent,
        "factor_arms": factors, "sequences": sequences,
        "matched_training_ticks": a["training_ticks"] == b["training_ticks"],
        "matched_retention_cycles": all(r["retention"]["sleep"]["natural_cycle"] and
            r["retention"]["awake_hold"]["awake_control_valid"] for r in sequences.values()),
        "release_permitted": False}
