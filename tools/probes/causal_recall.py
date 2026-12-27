"""Wave49: matched free-generation interventions on an exact disposable Flat.

All reference IDs are used only by the observer AFTER native generation.
No direct EOS intervention, new learning law, or automatic release.
"""
from collections import Counter
import math
import time

from tools.probes.causal_context_atlas import _anchor_api, _digest, _require
from tools.probes.memory_consolidation import validate_panel, classify_recall
from tools.probes.eos_diagnostics import diagnose_eos
from ziwago.organism.recall_probe import ARMS, recall_probe


def localize(output, diagnostic, eos):
    """Distinguish physical silence, raw Mesh preference and search selection."""
    if not diagnostic["main_beam_entered"] or diagnostic["generation_route"] != "beam_decoder":
        return {"stage": "no_native_beam", "first": None}
    trace = output.get("token_evidence_trace")
    if not isinstance(trace, list) or not trace or not isinstance(trace[0], dict):
        return {"stage": "missing_native_ledger", "first": None}
    first = trace[0]
    if first.get("position") != 0 or first.get("prefix") != []:
        return {"stage": "missing_first_position", "first": None}
    decision = first.get("decision", {})
    competition = first.get("wave49_competition", {})
    available = competition.get("available") is True
    selected = decision.get("selected_token_id") if decision.get("committed") is True else None
    if first.get("decision_status") in ("invalid_logits_shape", "non_finite_logits"):
        stage = "invalid_native_logits"
    elif first.get("mesh_event_available") is False:
        stage = "first_window_silent"
    elif first.get("mesh_event_available") is not True:
        stage = "missing_event_evidence"
    elif not available:
        stage = "missing_competition_evidence"
    elif selected == eos:
        stage = ("mesh_eos_argmax" if competition["argmax_id"] == eos
                 else "search_selected_eos_nonargmax")
    elif selected is not None:
        stage = "first_content_committed"
    else:
        stage = "event_without_committed_decision"
    context = first.get("context", {}) or {}
    channels = first.get("channels", {}).get("mesh_decoder", {}) or {}
    return {"stage": stage, "first": {
        "eventful": first.get("mesh_event_available"), "selected_id": selected,
        "competition": competition,
        "physical": first.get("wave49_physical", []),
        "spike_count": first.get("spike_count"),
        "mesh_winners": channels.get("mesh_winners"),
        "zonal_spikes": channels.get("zonal_spikes"),
        "rate_changes_argmax": channels.get("rate_changes_argmax"),
        "winner_without_rate": channels.get("winner_without_rate"),
        "context_norms": {k: context.get(k) for k in
                          ("readout_norm", "episodic_norm", "tdr_norm", "ca3_norm")},
        "recall_status": first.get("recall"),
        "dwell": first.get("adaptive_dwell", {}),
    }}


def _comparison(base, other):
    if base["status"] == "correct" and other["status"] != "correct":
        return "known_recall_lost_or_unavailable"
    if other["status"] == "correct" and base["status"] != "correct":
        return "exact_recall_recovered"
    b, a = base["localization"], other["localization"]
    first_b, first_a = b.get("first"), a.get("first")
    if not first_b or not first_a:
        return "missing_first_position"
    if first_b["eventful"] is False and first_a["eventful"] is True:
        return "first_event_recovered_not_exact_recall"
    if first_b["eventful"] is True and first_a["eventful"] is False:
        return "first_event_lost"
    if (b["stage"] in ("mesh_eos_argmax", "search_selected_eos_nonargmax")
            and a["stage"] == "first_content_committed"):
        return "initial_eos_avoided_not_exact_recall"
    return "no_observed_recall_recovery"


def analyze_runs(records):
    """Summarize complete paired observations; never tune against the panel."""
    groups = {}
    for r in records:
        _require(r["arm"] in ARMS and r["status"] in ("correct", "incorrect", "unavailable"),
                 "Invalid recall observation")
        g = groups.setdefault(r["case_id"], {})
        _require(r["arm"] not in g, "Duplicate case/arm")
        g[r["arm"]] = r
    _require(bool(groups) and all(set(g) == set(ARMS) for g in groups.values()), "Incomplete paired comparison")
    # Repeat control includes raw decision/physical evidence, text, clock, and
    # native weight hash; no elapsed wall-clock or arm name enters equality.
    compare = lambda r: {k: v for k, v in r.items() if k != "arm"}
    matched = all(compare(g["baseline"]) == compare(g["baseline_repeat"]) for g in groups.values())
    for g in groups.values():
        base = g["baseline"]
        _require(all(all(r[k] == base[k] for k in ("case_id", "family_id", "stimulus_sha256", "start_tick"))
                     and type(r["executed_ticks"]) is int and type(r["selected_clock_ticks"]) is int
                     and 0 <= r["selected_clock_ticks"] <= r["executed_ticks"]
                     for r in g.values()), "Unmatched native receipt identity or clock")
    start_weight_hashes = {r["start_weights_sha256"] for r in records}
    _require(len(start_weight_hashes) == 1, "Unmatched native starting weights")
    outcomes = {}
    for arm in ARMS:
        rows = [g[arm] for g in groups.values()]
        outcomes[arm] = {
            "cases": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
            "finish_reasons": dict(Counter(r["diagnostic"]["classification"] for r in rows)),
            "first_stages": dict(Counter(r["localization"]["stage"] for r in rows)),
            "paired_outcomes": dict(Counter(_comparison(g["baseline"], g[arm]) for g in groups.values())),
            "executed_ticks": sum(r["executed_ticks"] for r in rows),
            "selected_clock_ticks": sum(r["selected_clock_ticks"] for r in rows),
            "end_weight_inventory_matched": sum(r["end_weights_sha256"] == r["start_weights_sha256"] for r in rows),
            "actuated_awake_ticks": sum(len(r["actuator_rows"]) for r in rows),
        }
    return {"schema": "ziwago.causal_recall.v1", "baseline_repeat_matched": matched,
            "case_count": len(groups), "arms": outcomes,
            "status": ("PAIRED_DIAGNOSTIC_ONLY" if matched else "INCONCLUSIVE_UNMATCHED_REPEAT"),
            "release_permitted": False, "automatic_policy_selection": False}


def capture_causal_recall(core, cases, *, expected_panel_sha256, anchor_path, anchor_receipt,
                          disposable=False, max_cases=8, max_tokens=8, max_prompt_tokens=64,
                          max_executed_ticks=4096, max_seconds=300.):
    """Free native beam decoding from identical states, not teacher forcing.

    All physical ticks including speculative branches consume a scope budget.
    Run at an exclusive disposable source using external hard process limits
    on a full organism. No partial result on budget or restoration failure.
    """
    _require(disposable is True and not getattr(core, "_evaluation_depth", 0), "Exclusive disposable recipient required")
    _require(all(type(b) is int and b > 0 for b in (max_cases, max_tokens, max_prompt_tokens, max_executed_ticks))
             and max_cases <= 8 and max_tokens <= 16 and max_prompt_tokens <= 128 and
             max_executed_ticks <= 65536 and type(max_seconds) in (int,float) and
             math.isfinite(max_seconds) and max_seconds > 0, "Invalid native recall budget")
    for hook in ("external_sleep_phase_fn", "external_grounding_verifier_fn", "external_think_resolver_fn"):
        _require(getattr(core, hook, None) is None, "Nontransactional external callback: " + hook)
    cases = validate_panel(cases, expected_panel_sha256, max_cases=max_cases)
    started = time.monotonic()
    def check_time():
        if time.monotonic()-started >= max_seconds:
            raise TimeoutError("Wave49 time budget exhausted; no partial report")

    from ziwago.organism.native_slot_bundle import _inventory
    from ziwago.organism.trainer_handoff import data_sha256
    preflight, assert_current = _anchor_api()
    proof = preflight(core, anchor_path, anchor_receipt)
    anchor = anchor_receipt["anchor"]
    _require(proof["status"] == "EXACT_ANCHOR_VERIFIED" and proof["anchor"] == anchor
             and proof["restore_verified"] is True and proof["original_restored"] is True,
             "Exact preflight required")
    eos = core.eos_token_id
    _require(core.chemistry.is_awake and core.chemistry.phase == "awake" and
             core.life.cfg.language_full_window and core.life.cfg.ticks_per_token > 1 and
             type(eos) is int and eos in core.spiking_language_loop.token_to_col,
             "Awake full-window Flat with physical summary and registered EOS required")
    def weights():
        return data_sha256(_inventory(core)[0])
    start_sha = weights()
    prepared = []
    try:
        with core.evaluation_context(strict_content=True):
            for case in cases:
                ids = tuple(core.encode_text(case.prompt))
                options = tuple(tuple(core.encode_text(r)) for r in case.accepted_responses)
                _require(0 < len(ids) <= max_prompt_tokens and
                         all(0 < len(r) < max_tokens and eos not in r and
                             all(t in core.spiking_language_loop.token_to_col for t in r) for r in options),
                         "Registered nonempty response with EOS room required")
                prepared.append((case,options,ids))
            _require(len({r[2] for r in prepared}) == len(prepared), "Duplicate native prompts")
    finally:
        assert_current(core, anchor_receipt)
    used, records = 0, []
    for case, options, ids in prepared:
        for arm in ARMS:
            check_time()
            assert_current(core, anchor_receipt)
            _require(used < max_executed_ticks, "No physical tick budget remaining")
            try:
                with core.evaluation_context(strict_content=True):
                    # Only token-level CA3 and episodic cue routes are off;
                    # general hippocampus, sensory query, metabolic state stay native.
                    if arm == "hippocampal_cues_off":
                        core.episodic_token_evidence_enabled = False
                        core.apical_feedback_enabled = False
                    with recall_probe(core, arm, max_executed_ticks-used) as scope:
                        start_tick = int(core.chemistry.tick)
                        out = core.pure_neural_generate_response(
                            case.prompt, max_tokens=max_tokens, use_ngrams=False,
                            enable_active_inference=False, release_adaptation=False,
                            beam_width=2 if arm == "beam2" else 1,
                            branch_factor=2 if arm == "beam2" else 1,
                            mesh_recovery_extra_windows=1 if arm == "extra_dwell_1" else 0)
                        ticks = int(core.chemistry.tick)-start_tick
                        executed = scope.executed_ticks
                        actuators = list(scope.actuator_rows)
                    _require(start_tick == anchor["physical_tick"] and 0 <= ticks <= executed,
                             "Invalid selected/executed clock relation")
                    diagnostic = diagnose_eos(out, options, eos, ticks)
                    row = {"case_id": case.case_id, "family_id": case.family_id,
                           "stimulus_sha256": _digest(ids), "arm": arm, "start_tick": start_tick,
                           "start_weights_sha256": start_sha, "end_weights_sha256": weights(),
                           "selected_clock_ticks": ticks, "executed_ticks": executed,
                           "status": classify_recall(out, options, eos) if ticks > 0 else "unavailable",
                           "response": out.get("pure_weight_generated_response"),
                           "surface_ids": out.get("selected_surface_token_ids"),
                           "decoder_ids": out.get("selected_decoder_decision_token_ids"),
                           "diagnostic": diagnostic, "localization": localize(out, diagnostic, eos),
                           "actuator_rows": actuators}
            finally:
                assert_current(core, anchor_receipt)
            used += executed
            check_time()
            records.append(row)
    report = analyze_runs(records)
    return {"report": {**report, "source_restored": True, "anchor_sha256": anchor["runtime_sha256"],
                       "panel_sha256": expected_panel_sha256, "executed_ticks": used,
                       "evidence_kind": "native_free_generation_exact_rollback"},
            "records": records}
