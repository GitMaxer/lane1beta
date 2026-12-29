"""Wave50: matched native context learning experiment; no deployment route.

Compare two independent factors using identical pinned train events from an
exact disposable source: native dendritic imprint and prior-error balancing
of the native SLL teaching gain. Free generation receives ONLY the prompt.
"""
from collections import Counter
from copy import deepcopy
from statistics import mean
import math
import time

from tools.probes.causal_context_atlas import _anchor_api, _require, _digest
from tools.probes.memory_consolidation import validate_panel, classify_recall
from tools.probes.eos_diagnostics import diagnose_eos
from tools.probes.causal_recall import localize
from ziwago.organism.token_balance import token_training_scope, KINDS
from ziwago.organism.recall_probe import recall_probe

ARMS = {
    "baseline": (False, False),
    "dendritic": (True, False),
    "token_balance": (False, True),
    "joint": (True, True),
}

# Fixed training modules; only the query representation and sensory
# exposure budget differ. No selection from the protected cases.
ROLE_ARMS = {
    "native": "native",
    "role_address": "role_address",
    "native_theta": "native_theta",
    "role_address_theta": "role_address_theta",
}


# 2x2x2: address is fixed to Wave51's role transport; independent
# adaptive dwell, single associative deferral and training-only credit.
ADAPTIVE_ARMS = {
    name + ("_credit" if credit else ""): (mode, credit)
    for name, mode in (
        ("fixed", "role_address_theta"),
        ("fixed_retry", "role_address_theta_retry"),
        ("adaptive", "role_address_adaptive"),
        ("adaptive_retry", "role_address_adaptive_retry"))
    for credit in (False, True)
}


def contrast_summary(presentations):
    counts = Counter()
    deltas = []
    for p in presentations:
        for r in p["receipts"]:
            c = r["wave52_credit"]
            counts["observed"] += 1
            counts[c["status"]] += 1
            requested = c["requested_fraction"]
            _require(0. <= requested <= .5 and (c["enabled"] or requested == 0.),
                     "Invalid requested episodic contrast")
            counts["requested"] += int(requested > 0)
            native = c["native_credit"]
            if requested > 0 and r["loss_status"] == "scored":
                _require(native is not None, "Missing consumed native contrast receipt")
            if native is None:
                continue
            _require(r["loss_status"] == "scored" and native["requested_fraction"] == requested,
                     "Contrast must consume a scored native prediction")
            applied = native["applied_fraction"]
            _require(0. <= applied <= requested, "Contrast credit exceeded request")
            if applied > 0:
                _require(native["status"] == "applied" and c["status"] == "eligible"
                         and native["foil_token_id"] == r["predicted_before_update"]
                         and native["foil_token_id"] != r["target_token_id"]
                         and native["target_credit_before"] == native["target_credit_after"]
                         and abs(native["negative_mass_before"] - native["negative_mass_after"]) <= 1e-5
                         and native["foil_credit_after"] <= native["foil_credit_before"],
                         "Native contrast violated CE mass / foil identity")
                counts["applied"] += 1
                deltas.append(c["readout_applied_delta_norm"])
            else:
                counts["already_correct"] += 1
    return {"counts": dict(counts), "applied_positions": counts["applied"],
            "actual_projector_delta_norm_sum": sum(deltas) if deltas else None}


def role_geometry(rows):
    """Distinguish actual cue separation from successful generation."""
    train = [r["role_preparation"]["query"] for r in rows.values()
             if r["split"] == "train"]
    pairs = []
    for i, a in enumerate(train):
        for b in train[i+1:]:
            av, bv = a["chosen_vector"], b["chosen_vector"]
            denom = math.sqrt(sum(x*x for x in av)*sum(x*x for x in bv))
            pairs.append({"chosen_cosine": sum(x*y for x,y in zip(av,bv))/denom if denom else None,
                          "native_same_hash": a["native_sha256"] == b["native_sha256"],
                          "chosen_same_hash": a["chosen_sha256"] == b["chosen_sha256"]})
    return pairs


def credit_summary(presentations, eos):
    """Denominators retain all planned targets, including unpresented ones."""
    totals = {k: Counter() for k in KINDS}
    nll, gains, deltas = ({k: [] for k in KINDS} for _ in range(3))
    for p in presentations:
        targets, rows = p["targets"], p["receipts"]
        _require(bool(targets) and targets[-1] == eos and eos not in targets[:-1]
                 and len(rows) <= len(targets), "Invalid training target schedule")
        for i, t in enumerate(targets):
            kind = "eos" if t == eos else "content"
            count = totals[kind]
            count["planned"] += 1
            if i >= len(rows):
                count["unpresented"] += 1
                continue
            r = rows[i]
            ctrl = r["wave50_balance"]
            _require(r["target_position"] == i and r["target_token_id"] == t
                     and r["prefix_ids"] == targets[:i] and ctrl["kind"] == kind,
                     "Native token receipt does not match planned target")
            _require(.5 <= ctrl["factor"] <= 1. and
                     0 <= ctrl["applied_gain"] <= ctrl["native_gain"] <= 2.2
                     and ctrl["applied_gain"] == ctrl["factor"]*ctrl["native_gain"],
                     "Invalid physiological credit receipt")
            status = r["loss_status"]
            _require(status in ("scored", "eventless", "not_updated"), "Unknown native credit status")
            count[status] += 1
            if status == "scored":
                _require(r["mesh_event_available"] is True and type(r["loss"]) in (int, float)
                         and math.isfinite(r["loss"]) and r["loss"] >= 0,
                         "Missing native eventful loss")
                nll[kind].append(r["loss"])
                gains[kind].append(ctrl["applied_gain"])
                count["correct_before_update"] += int(r["predicted_before_update"] == t)
                count["damped_scored"] += int(ctrl["factor"] < 1.)
                delta = ctrl.get("readout_applied_delta_norm")
                if delta is not None:
                    _require(type(delta) in (float, int) and math.isfinite(delta) and delta >= 0,
                             "Invalid native applied weight delta")
                    deltas[kind].append(delta)
            else:
                _require(r["loss"] is None, "Unscored position must not invent NLL")
    return {k: {**{field: totals[k][field] for field in
                   ("planned", "unpresented", "scored", "eventless", "not_updated",
                    "correct_before_update", "damped_scored")},
                "mean_native_nll": mean(nll[k]) if nll[k] else None,
                "mean_applied_gain": mean(gains[k]) if gains[k] else None,
                "actual_projector_delta_norm_sum": sum(deltas[k]) if deltas[k] else None,
                "measured_projector_deltas": len(deltas[k])}
            for k in KINDS}


def source_states(context):
    """Explain a missing/zero cue from the measured native receipt."""
    out = {}
    diagnostics = context.get("source_score_diagnostics", {}) or {}
    for key, candidates in (("readout", "readout_context_candidates"),
                            ("episodic", "episodic_candidates"),
                            ("tdr", "tdr_context_candidates"), ("ca3", None)):
        norm = context.get(key + "_norm")
        d = diagnostics.get(key, {}) or {}
        count = context.get(candidates) if candidates else None
        if norm is None:
            state = "missing"
        elif norm > 0:
            state = "active"
        elif key == "ca3":
            state = context.get("ca3_trace_status") or "zero_cue"
        elif count == 0:
            state = "no_candidates"
        elif d.get("candidate_count", 0) > 1 and d.get("selected_score_span") == 0.:
            state = "flat_scores"
        else:
            state = "zero_cue"
        out[key] = {"state": state, "norm": norm, "candidates": count,
                    "source_scores": d}
    out["episodic"]["retrieval_status"] = context.get("episodic_status")
    out["ca3"].update(trace_status=context.get("ca3_trace_status"),
                      pole_idx=context.get("ca3_pole_idx"),
                      match_resonance=context.get("ca3_match_resonance"),
                      cue_available=context.get("ca3_cue_available"),
                      swr_status=context.get("ca3_swr_status"))
    return out


def physical_profile(frames):
    """Aggregate only valid native zone rows; eventless is not zero evidence."""
    zones = [z for f in frames for z in f.get("zones", []) if z.get("valid") is True]
    required = ("cell_count", "supra_count", "refractory_blocked_supra_count",
                "metabolic_blocked_supra_count", "emitted_supra_count")
    valid = [z for z in zones if all(type(z.get(k)) is int and z[k] >= 0 for k in required)]
    sums = {k: sum(z[k] for z in valid) for k in required}
    cells = sums["cell_count"]
    return {"valid_zone_rows": len(valid), **sums,
            "supra_fraction": sums["supra_count"]/cells if cells else None,
            "emitted_supra_fraction": sums["emitted_supra_count"]/cells if cells else None}


def discrimination(rows):
    """Correct distinguishable native onsets, not merely different hashes."""
    train = [r for r in rows.values() if r["split"] == "train"]
    expected = [r["expected_onsets"][0] for r in train]
    first = [r["first"]["selected_id"] if r["first"] and r["first"]["eventful"] is True
             else None for r in train]
    return {"train_cases": len(train), "distinct_expected_onsets": len(set(expected)),
            "committed_first_decisions": sum(t is not None for t in first),
            "correct_onsets": sum(a == b for a,b in zip(first, expected)),
            "distinct_selected_onsets": len(set(t for t in first if t is not None)),
            "all_correct_distinct_onsets": bool(len(train) >= 2 and
                len(set(expected)) == len(train) and first == expected),
            "exact_train_recall": sum(r["status"] == "correct" for r in train),
            "exact_protected_recall": sum(r["status"] == "correct" for r in rows.values()
                                         if r["split"] == "protected"),
            "statuses": dict(Counter(r["status"] for r in rows.values()))}


class _RollbackArm(Exception):
    pass


def run_context_learning(core, corpus, keys, protected, *, expected_corpus_sha256,
                         expected_panel_sha256, anchor_path, anchor_receipt,
                         disposable=False, rounds=2, max_tokens=4,
                         recovery_extra_windows=1, max_train_ticks=512,
                         max_eval_ticks=4096, max_seconds=300., compare_role_address=False,
                         compare_adaptive_theta=False, compare_read_first=False, compare_contextual_sequence=False,
                         compare_position_credit=False, compare_transition_credit=False, compare_sequence_closure=False,
                         compare_episodic_competition=False, competition_replication=False,
                         compare_shared_interference=False, shared_replication=False, compare_residual_replay=False, compare_residual_learning=False, compare_contact_budget=False, compare_codec_specialization=False,compare_codec_qualification=False,compare_contact_allocation=False,compare_specificity_consolidation=False,compare_readout_coupling=False,compare_compartment_readout=False,compare_retention_aging=False,compare_threshold_recall=False,compare_replay_concentration=False,compare_origin_retention=False,compare_coverage_concentration=False,compare_selective_clearance=False,compare_cue_excitability=False,compare_dendritic_cue=False,compare_origin_cue=False,compare_origin_transport=False):
    """Exact source, four arms, fixed order and opportunities; no held-out fit.

    Caller must use an exclusive disposable recipient. Hard tick budgets
    include all actual train and speculative evaluation ticks; wall time is
    cooperative. No result is returned on budget or source-restore failure.
    """
    _require(disposable is True and not getattr(core, "_evaluation_depth", 0),
             "Exclusive disposable native source required")
    _require(type(rounds) is int and 1 <= rounds <= 4 and type(max_tokens) is int
             and 2 <= max_tokens <= 16 and type(recovery_extra_windows) is int
             and 0 <= recovery_extra_windows <= 4 and type(max_train_ticks) is int
             and 1 <= max_train_ticks <= 8192 and type(max_eval_ticks) is int
             and 1 <= max_eval_ticks <= 65536 and type(max_seconds) in (float, int)
             and math.isfinite(max_seconds) and max_seconds > 0, "Invalid Wave50 experiment budget")
    _require(all(type(b) is bool for b in (compare_role_address, compare_adaptive_theta, compare_read_first, compare_contextual_sequence, compare_position_credit, compare_transition_credit, compare_sequence_closure, compare_episodic_competition, compare_shared_interference, compare_residual_replay, compare_residual_learning, compare_contact_budget, compare_codec_specialization,compare_codec_qualification,compare_contact_allocation,compare_specificity_consolidation,compare_readout_coupling,compare_compartment_readout,compare_retention_aging,compare_threshold_recall,compare_replay_concentration,compare_origin_retention,compare_coverage_concentration,compare_selective_clearance,compare_cue_excitability,compare_dendritic_cue,compare_origin_cue,compare_origin_transport))
             and sum((compare_role_address, compare_adaptive_theta, compare_read_first, compare_contextual_sequence, compare_position_credit, compare_transition_credit, compare_sequence_closure, compare_episodic_competition, compare_shared_interference, compare_residual_replay, compare_residual_learning, compare_contact_budget, compare_codec_specialization,compare_codec_qualification,compare_contact_allocation,compare_specificity_consolidation,compare_readout_coupling,compare_compartment_readout,compare_retention_aging,compare_threshold_recall,compare_replay_concentration,compare_origin_retention,compare_coverage_concentration,compare_selective_clearance,compare_cue_excitability,compare_dendritic_cue,compare_origin_cue,compare_origin_transport)) <= 1
             and type(competition_replication) is bool and (not competition_replication or compare_episodic_competition)
             and type(shared_replication) is bool and (not shared_replication or compare_shared_interference),
             "Invalid or conflicting query comparison flags")
    compare_origin_cue = compare_origin_cue or compare_origin_transport
    compare_dendritic_cue = compare_dendritic_cue or compare_origin_cue
    compare_cue_excitability = compare_cue_excitability or compare_dendritic_cue
    fixed_learned = compare_read_first or compare_contextual_sequence or compare_position_credit or compare_transition_credit or compare_sequence_closure or compare_episodic_competition or compare_shared_interference or compare_residual_replay or compare_residual_learning or compare_contact_budget or compare_codec_specialization or compare_codec_qualification or compare_contact_allocation or compare_specificity_consolidation or compare_readout_coupling or compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability
    role_comparison = compare_role_address or compare_adaptive_theta or fixed_learned
    for hook in ("external_sleep_phase_fn", "external_grounding_verifier_fn", "external_think_resolver_fn"):
        _require(getattr(core, hook, None) is None, "Nontransactional external callback: " + hook)
    from tools.probes.memory_resilience import prepare_pressure, prepare_native_pairs
    from ziwago.organism.flat import _checkpoint_restore_transaction
    from ziwago.organism.native_slot_bundle import _inventory
    from ziwago.organism.trainer_handoff import data_sha256, _quiescent

    start_time = time.monotonic()
    def check_time():
        if time.monotonic()-start_time >= max_seconds:
            raise TimeoutError("Wave50 time budget exhausted; no partial report")

    protected = validate_panel(protected, expected_panel_sha256, max_cases=8)
    plan = prepare_pressure(corpus, keys, expected_corpus_sha256=expected_corpus_sha256,
                            max_pairs=8, max_positions=64)
    preflight, assert_current = _anchor_api()
    proof = preflight(core, anchor_path, anchor_receipt)
    anchor = anchor_receipt["anchor"]
    _require(proof["status"] == "EXACT_ANCHOR_VERIFIED" and proof["anchor"] == anchor
             and proof["restore_verified"] is True and proof["original_restored"] is True,
             "Exact preflight required")
    eos = core.eos_token_id
    _require(core.chemistry.is_awake and core.chemistry.phase == "awake"
             and core.learning_enabled and core.life.learning_enabled
             and core.life.cfg.language_full_window and core.life.cfg.ticks_per_token > 1
             and eos in core.spiking_language_loop.token_to_col,
             "Full-window awake learning-capable Flat required")
    def weights():
        return data_sha256(_inventory(core)[0])

    start_weights = weights()
    cases, protected_ids = {}, set()
    try:
        with core.evaluation_context(strict_content=True):
            for case in protected:
                ids = tuple(core.encode_text(case.prompt))
                options = tuple(tuple(core.encode_text(r)) for r in case.accepted_responses)
                _require(0 < len(ids) <= 64 and ids not in protected_ids
                         and all(0 < len(o) < max_tokens and eos not in o
                                 and all(t in core.spiking_language_loop.token_to_col for t in o)
                                 for o in options), "Invalid protected native stimulus/options")
                protected_ids.add(ids)
                cases["protected/" + case.case_id] = (case.prompt, options, "protected")
            native = prepare_native_pairs(core, plan, protected_ids, {p.family_id for p in protected})
            # Flat training reconstructs prompt text from token IDs before
            # clause/CA3 addressing. A lossy test codec could make a different
            # stimulus than the free-gen input despite a matching ID digest.
            _require(all(tuple(core.encode_text(core.decode_tokens(list(ids)).strip())) == ids
                         for p in plan.pairs for ids in (p.prompt_ids, p.answer_ids)),
                     "Wave50 native training codec is not round-trip reversible")
            _require(all(len(p.answer_ids) < max_tokens for p in plan.pairs)
                     and len({p.prompt_ids for p in plan.pairs}) == len(plan.pairs)
                     and len({p.answer_ids[0] for p in plan.pairs}) >= 2,
                     "Contrastive panel needs distinct prompts and at least two distinct target onsets")
            for p in plan.pairs:
                cases["train/" + p.key] = (p.prompt, (p.answer_ids,), "train")
    finally:
        assert_current(core, anchor_receipt)

    eval_ticks = 0
    def measure(query_mode="native", *, probe_arm="baseline", residual_bank=None, token_cues_off=False, drive_journal=None, threshold_mode=None, cue_plan=None):
        nonlocal eval_ticks
        _require(type(token_cues_off) is bool and (not token_cues_off or compare_readout_coupling),
                 "Token-cue ablation is restricted to Wave66")
        _require(drive_journal is None or compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability,"Drive observer restricted to Wave67–74")
        _require(threshold_mode is None or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability,"Threshold mode restricted to Wave69–74")
        _require(cue_plan is None or (compare_cue_excitability and threshold_mode is not None),"Cue plan restricted to Wave74")
        if compare_shared_interference and probe_arm=="baseline":
            probe_arm="prefix_observe"
        results = {}
        for case_id, (prompt, options, split) in cases.items():
            check_time()
            before = weights()
            with core.evaluation_context(strict_content=True):
                if token_cues_off:
                    # Existing Wave49 token-level episodic and apical cue actuators.
                    # General hippocampal query preparation and physical clock stay native.
                    core.episodic_token_evidence_enabled = False
                    core.apical_feedback_enabled = False
                if eval_ticks >= max_eval_ticks:
                    raise TimeoutError("Wave50 evaluation tick budget exhausted")
                from contextlib import nullcontext
                if drive_journal is not None:
                    from ziwago.organism.compartment_probe import compartment_probe
                    drive_context=compartment_probe(core,drive_journal)
                else:
                    drive_context=nullcontext(None)
                if threshold_mode is not None:
                    from ziwago.organism.threshold_recall import threshold_scope
                    threshold_context=threshold_scope(core,threshold_mode,cue_plan=cue_plan)
                else:
                    threshold_context=nullcontext(None)
                with recall_probe(core, probe_arm, max_eval_ticks-eval_ticks,
                                  capture_context_discrimination=True,
                                  capture_role_addressing=role_comparison, residual_bank=residual_bank,
                                  capture_native_scores=compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability) as scope, drive_context as drive_scope, threshold_context as threshold:
                    start = int(core.chemistry.tick)
                    output = core.pure_neural_generate_response(
                        prompt, max_tokens=max_tokens, use_ngrams=False,
                        enable_active_inference=False, release_adaptation=False,
                        beam_width=1, branch_factor=1,
                        mesh_recovery_extra_windows=recovery_extra_windows,
                        **({"query_preparation_mode": query_mode} if role_comparison else {}))
                    ticks = int(core.chemistry.tick)-start
                    executed = scope.executed_ticks
                _require(0 <= ticks <= executed, "Invalid free-generation clock")
                _require(weights() == before, "Read-only native weights changed")
                d = diagnose_eos(output, options, eos, ticks)
                loc = localize(output, d, eos)
                first = loc["first"]
                ledger = (output.get("token_evidence_trace") or [{}])[0]
                if first is not None:
                    first["sources"] = source_states(ledger.get("context", {}) or {})
                    first["activity"] = physical_profile(first["physical"])
                    first["fingerprints"] = ledger.get("wave50_discrimination", {})
                # Reference options first affect the classification here,
                # after the native prompt-only generation has finished.
                results[case_id] = {"split": split, "expected_onsets": sorted({o[0] for o in options}),
                    "expected_ids": options,
                    "status": classify_recall(output, options, eos) if ticks > 0 else "unavailable",
                    "response": output.get("pure_weight_generated_response"),
                    "surface_ids": output.get("selected_surface_token_ids"),
                    "decoder_ids": output.get("selected_decoder_decision_token_ids"),
                    "diagnostic": d, "first_stage": loc["stage"], "first": first,
                    "selected_ticks": ticks, "executed_ticks": executed}
                if compare_residual_replay or compare_residual_learning or compare_contact_budget or compare_codec_specialization or compare_codec_qualification or compare_contact_allocation or compare_specificity_consolidation or compare_readout_coupling or compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability:
                    from tools.probes.residual_replay import compact_trace
                    results[case_id]["wave60_trace"] = compact_trace(output)
                if compare_readout_coupling or compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability:
                    from ziwago.organism.readout_coupling import compact_readout
                    results[case_id]["wave66_trace"] = compact_readout(output)
                if compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability:
                    from ziwago.organism.decoder_margin import margin_rows,associate_drive
                    trace=results[case_id]["wave66_trace"]
                    results[case_id]["wave67_margin"]=margin_rows(trace,options,eos)
                    if drive_scope is not None:
                        results[case_id]["wave67_drive"]=associate_drive(trace,drive_scope.rows,drive_scope.columns)
                if threshold is not None:
                    from ziwago.organism.threshold_recall import associate_threshold
                    results[case_id]["wave69_threshold"]=associate_threshold(
                        results[case_id]["wave66_trace"],threshold.rows,
                        [cid for cid,_ in threshold.columns.values()])
                if compare_shared_interference:
                    from tools.probes.shared_interference import compact_trace
                    results[case_id]["wave59_trace"] = compact_trace(output)
                if compare_contextual_sequence:
                    results[case_id]["wave54_probe"] = {"arm": probe_arm, "actuator_rows": scope.actuator_rows}
                if role_comparison:
                    query, = scope.query_rows
                    prep = [r for r in scope.hippo_rows if r["tick"] <= query["end_tick"]]
                    _require(prep and len(prep) == query["end_tick"],
                             "Missing actual hippocampal preparation tick")
                    results[case_id]["role_preparation"] = {
                        "query": query, "hippo_rows": scope.hippo_rows,
                        "prep_hippo_ticks": len(prep),
                        "prep_allowed": sum(not r["gate_blocked"] for r in prep),
                        "prep_direct_recall_ticks": sum(bool(r["direct_ids"]) for r in prep),
                        "prep_consumed_windows": sum(r["retrieval_consumed"] for r in prep),
                    }
            _require(weights() == before, "Read-only rollback weight mismatch")
            eval_ticks += executed
        return results

    try:
        before = measure("role_address_theta" if compare_adaptive_theta or fixed_learned else "native")
    finally:
        assert_current(core, anchor_receipt)
    reports = {}
    arms = ({"fixed": (True, False)} if fixed_learned else
            dict.fromkeys(ADAPTIVE_ARMS, (True, False)) if compare_adaptive_theta else
            dict.fromkeys(ROLE_ARMS, (True, False)) if compare_role_address else ARMS)
    for arm, (dendritic, balance) in arms.items():
        query_mode, contrast = (ADAPTIVE_ARMS[arm] if compare_adaptive_theta or fixed_learned else
                                (ROLE_ARMS[arm], None) if compare_role_address else ("native", None))
        check_time()
        assert_current(core, anchor_receipt)
        try:
            with _checkpoint_restore_transaction(core):
                modules = ("spiking", "hippocampus") + (("dendritic",) if dendritic else ())
                presentations = []
                clock, phase_rows, replay = (int(core.chemistry.tick),
                    len(core.chemistry.phase_events), core.life.replay_events)
                with token_training_scope(core, max_ticks=max_train_ticks, balance=balance,
                                          episodic_contrast=contrast) as scope:
                    for epoch in range(rounds):
                        for i, pair in enumerate(native):
                            check_time()
                            result = core.train_wave_with_neuromodulator_reward(
                                [deepcopy(pair)], wave_idx=epoch*len(native)+i+1, training_modules=modules,
                                mesh_recovery_extra_windows=recovery_extra_windows,
                                **({"query_preparation_mode": query_mode} if role_comparison else {}))
                            row, = result["pair_training_statuses"]
                            presentations.append({"key": plan.pairs[i].key, "round": epoch,
                                "targets": [*pair.response_ids, eos], "receipts": row["token_credit_receipts"],
                                "training_status": row["training_status"], "module_updates": row["module_updates"],
                                "episode_trace_status": row.get("episode_trace_status"),
                                "reason": row.get("reason"),
                                "hippocampal_store_attempts": result["hippocampal_episode_store_attempts"]})
                            if compare_adaptive_theta:
                                _require(len(scope.query_rows) == len(presentations),
                                         "Missing native training query receipt")
                                presentations[-1]["query_preparation"] = scope.query_rows[-1]
                            _require(core.chemistry.is_awake and core.life.replay_events == replay
                                     and all(p.get("to") == "awake" for p in core.chemistry.phase_events[phase_rows:]),
                                     "Training left matched awake regime")
                    train_ticks = scope.executed_ticks
                _quiescent(core)
                _require(int(core.chemistry.tick)-clock == train_ticks, "Training clock mismatch")
                credits = credit_summary(presentations, eos)
                trained_weights = weights()
                after = measure(query_mode)
                reports[arm] = {"modules": modules, "balance_enabled": balance,
                    "physical_training_ticks": train_ticks, "initial_weights_sha256": start_weights,
                    "final_weights_sha256": trained_weights,
                    "schedule_sha256": _digest([(p["key"], p["round"], p["targets"]) for p in presentations]),
                    "credit": credits, "presentations": presentations, "recall": after,
                    "discrimination": discrimination(after)}
                if role_comparison:
                    readout = core.dendritic_plateau_readout
                    reports[arm].update(query_mode=query_mode, role_geometry=role_geometry(after),
                        readout_pole_statuses=[readout.episode_trace_status(i) for i in
                                              range(int(readout.w_ca3_attractors.shape[0]))])
                if compare_adaptive_theta:
                    reports[arm].update(episodic_contrast_enabled=contrast,
                                        episodic_credit=contrast_summary(presentations))
                    if arm == "fixed":
                        from tools.probes.episodic_credit_qualification import qualify_rehearsal
                        reports[arm]["read_first_rehearsal"] = qualify_rehearsal(
                            core, native, [p.key for p in plan.pairs], check_time=check_time,
                            max_ticks=max_train_ticks,
                            recovery_extra_windows=recovery_extra_windows)
                if compare_read_first:
                    from tools.probes.read_first_consolidation import run_read_first
                    reports[arm]["read_first_consolidation"] = run_read_first(
                        core, native, [p.key for p in plan.pairs], after, measure=measure,
                        check_time=check_time, max_ticks=max_train_ticks-train_ticks,
                        recovery_extra_windows=recovery_extra_windows)
                if compare_contextual_sequence:
                    from tools.probes.contextual_sequence import run_contextual_sequence, continuation_evidence
                    for row in after.values():
                        row["wave54_continuation"] = continuation_evidence(row)
                    reports[arm]["contextual_sequence"] = run_contextual_sequence(
                        core, native, [p.key for p in plan.pairs], after, measure=measure,
                        check_time=check_time, max_ticks=max_train_ticks-train_ticks,
                        recovery_extra_windows=recovery_extra_windows)
                if compare_position_credit:
                    from tools.probes.position_credit_replay import run_position_credit_replay
                    reports[arm]["position_credit_replay"] = run_position_credit_replay(
                        core, native, [p.key for p in plan.pairs], after, measure=measure,
                        check_time=check_time, max_ticks=max_train_ticks-train_ticks)
                if compare_transition_credit:
                    from tools.probes.transition_replay import run_transition_replay
                    reports[arm]["transition_replay"] = run_transition_replay(
                        core,native,[p.key for p in plan.pairs],after,measure=measure,
                        check_time=check_time,max_ticks=max_train_ticks-train_ticks)
                if compare_sequence_closure:
                    from tools.probes.transition_replay import run_transition_replay
                    reports[arm]["sequence_closure"] = run_transition_replay(
                        core,native,[p.key for p in plan.pairs],after,measure=measure,
                        check_time=check_time,max_ticks=max_train_ticks-train_ticks,
                        closure=True,cycles=8 if len(native)==2 else 6)
                if compare_episodic_competition:
                    from tools.probes.transition_replay import run_transition_replay
                    reports[arm]["episodic_competition"] = run_transition_replay(
                        core,native,[p.key for p in plan.pairs],after,measure=measure,
                        check_time=check_time,max_ticks=max_train_ticks-train_ticks,
                        closure=True,competition=True,competition_replication=competition_replication,cycles=6)
                if compare_shared_interference:
                    from tools.probes.transition_replay import run_transition_replay
                    reports[arm]["shared_interference"] = run_transition_replay(
                        core,native,[p.key for p in plan.pairs],after,measure=measure,
                        check_time=check_time,max_ticks=max_train_ticks-train_ticks,
                        closure=True,shared=True,shared_replication=shared_replication,cycles=6)
                if compare_residual_replay:
                    from tools.probes.residual_replay import run_residual_replay
                    reports[arm]["residual_replay"] = run_residual_replay(
                        core,native,[p.key for p in plan.pairs],after,measure=measure,
                        check_time=check_time,max_ticks=max_train_ticks-train_ticks)
                if compare_residual_learning or compare_contact_budget or compare_codec_specialization or compare_codec_qualification or compare_contact_allocation or compare_specificity_consolidation or compare_readout_coupling or compare_compartment_readout or compare_retention_aging or compare_threshold_recall or compare_replay_concentration or compare_origin_retention or compare_coverage_concentration or compare_selective_clearance or compare_cue_excitability:
                    from tools.probes.residual_learning import run_residual_learning
                    reports[arm]["cue_excitability" if compare_cue_excitability else "selective_clearance" if compare_selective_clearance else "coverage_concentration" if compare_coverage_concentration else "origin_retention" if compare_origin_retention else "replay_concentration" if compare_replay_concentration else "threshold_recall" if compare_threshold_recall else "retention_aging" if compare_retention_aging else "compartment_readout" if compare_compartment_readout else "readout_coupling" if compare_readout_coupling else "specificity_consolidation" if compare_specificity_consolidation else "contact_allocation" if compare_contact_allocation else "codec_qualification" if compare_codec_qualification else "codec_specialization" if compare_codec_specialization else "contact_budget" if compare_contact_budget else "residual_learning"] = run_residual_learning(
                        core,native,[p.key for p in plan.pairs],after,measure=measure,
                        check_time=check_time,max_ticks=max_train_ticks-train_ticks,wave62=compare_contact_budget,wave63=compare_codec_specialization,wave63b=compare_codec_qualification,wave64=compare_contact_allocation,wave65=compare_specificity_consolidation,wave66=compare_readout_coupling,wave67=compare_compartment_readout,wave68=compare_retention_aging,wave69=compare_threshold_recall,wave70=compare_replay_concentration,wave71=compare_origin_retention,wave72=compare_coverage_concentration,wave73=compare_selective_clearance,wave74=compare_cue_excitability and not compare_dendritic_cue,wave75=compare_dendritic_cue and not compare_origin_cue,wave76=compare_origin_cue and not compare_origin_transport,wave77=compare_origin_transport)
                raise _RollbackArm()
        except _RollbackArm:
            pass
        finally:
            assert_current(core, anchor_receipt)
    _require(len({r["schedule_sha256"] for r in reports.values()}) == 1, "Unmatched native training schedule")
    scored = any(r["credit"][k]["scored"] for r in reports.values() for k in KINDS)
    return {"schema": ("ziwago.native_origin_transport.v1" if compare_origin_transport else "ziwago.native_origin_cue.v1" if compare_origin_cue else "ziwago.native_dendritic_cue.v1" if compare_dendritic_cue else "ziwago.native_cue_excitability.v1" if compare_cue_excitability else
                        "ziwago.native_selective_clearance.v1" if compare_selective_clearance else
                        "ziwago.native_coverage_concentration.v1" if compare_coverage_concentration else
                        "ziwago.native_origin_retention.v1" if compare_origin_retention else
                        "ziwago.native_replay_concentration.v1" if compare_replay_concentration else
                        "ziwago.native_threshold_recall.v1" if compare_threshold_recall else
                        "ziwago.native_retention_aging.v1" if compare_retention_aging else
                        "ziwago.native_compartment_readout.v1" if compare_compartment_readout else
                        "ziwago.native_replay_readout_coupling.v1" if compare_readout_coupling else
                        "ziwago.native_specificity_consolidation.v1" if compare_specificity_consolidation else
                        "ziwago.native_contact_allocation.v1" if compare_contact_allocation else
                        "ziwago.native_codec_qualification.v1" if compare_codec_qualification else
                        "ziwago.codec_contact_specialization.v1" if compare_codec_specialization else
                        "ziwago.contact_budget_agreement_credit.v1" if compare_contact_budget else
                        "ziwago.capacity_residual_learning.v1" if compare_residual_learning else
                        "ziwago.episodic_residual_replay.v1" if compare_residual_replay else
                        "ziwago.shared_interference.v1" if compare_shared_interference else
                        "ziwago.episodic_competition.v1" if compare_episodic_competition else
                        "ziwago.sequence_closure.v1" if compare_sequence_closure else
                        "ziwago.transition_replay.v1" if compare_transition_credit else
                        "ziwago.position_credit_replay.v1" if compare_position_credit else
                        "ziwago.contextual_sequence.v1" if compare_contextual_sequence else
                        "ziwago.read_first_consolidation.v1" if compare_read_first else
                        "ziwago.adaptive_theta_credit.v1" if compare_adaptive_theta else
                        "ziwago.role_addressing.v1" if compare_role_address else "ziwago.context_learning.v1"),
            "status": "NATIVE_DIAGNOSTIC_ONLY" if scored else "INCONCLUSIVE_NO_SCORED_MESH_LEARNING",
            "source_restored": True, "release_permitted": False, "automatic_policy_selection": False,
            "anchor_sha256": anchor["runtime_sha256"], "plan_sha256": plan.sha256,
            "panel_sha256": expected_panel_sha256, "rounds": rounds,
            "recovery_extra_windows": recovery_extra_windows, "eval_executed_ticks": eval_ticks,
            "matched_training_ticks": len({r["physical_training_ticks"] for r in reports.values()}) == 1,
            "before": before, "before_discrimination": discrimination(before), "arms": reports}
