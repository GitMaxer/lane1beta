"""Paired whole-route TDR intervention on disposable native CPU owners.

The legacy ablation mapping's "tdr" key is not an implemented switch on
the qualified base. This detached probe uses Flat.tdr_enabled instead,
observes the actual proposal and native decoder calls, and requires exact
owner rollback. This removes both the TDR cue AND its dendritic addressing;
it is not a cue-only attribution or a new decoding policy.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
import math
import time


@contextmanager
def _observe_method(owner, name, observer):
    original = getattr(owner, name)
    had = name in vars(owner)
    prior = vars(owner).get(name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        return observer(original, *args, **kwargs)

    setattr(owner, name, wrapped)
    try:
        yield
    finally:
        if had:
            setattr(owner, name, prior)
        else:
            delattr(owner, name)


def _tdr_observer(core, enabled, calls):
    def observed(original, *args, **kwargs):
        tick = int(core.chemistry.tick)
        if core.tdr_enabled is not enabled:
            raise RuntimeError("actual TDR switch changed during rollout")
        scores = original(*args, **kwargs)
        report = core._last_tdr_report
        if (not isinstance(scores, dict)
                or any(type(k) is not int or not math.isfinite(float(v))
                       for k, v in scores.items())):
            raise ValueError("invalid native TDR context scores")
        if not enabled and (scores or report is not None):
            raise ValueError("TDR-off call produced a proposal or context scores")
        if report is not None and (
                not isinstance(report, dict)
                or report.get("role") != "mesh_context_address"
                or report.get("decoder_whitelist") is not False):
            raise ValueError("TDR proposal is not native context-only evidence")
        calls.append({
            "tick_before": tick,
            "proposal_present": report is not None,
            "selected_tokens": list((report or {}).get("selected_tokens", ())),
            "context_score_count": len(scores),
        })
        return scores
    return observed


def _distribution_observer(core, observations):
    from ziwago.organism.trainer_handoff import data_sha256

    def observed(original, *args, **kwargs):
        tokens, logits, out, l5 = original(*args, **kwargs)
        loop = core.spiking_language_loop
        context = core.last_token_evidence_trace[-1].get("context", {})
        tdr_norm = context.get("tdr_norm")
        tdr_count = context.get("tdr_context_candidates")
        readout_count = context.get("readout_context_candidates")
        if (type(tdr_norm) not in (int, float) or not math.isfinite(tdr_norm)
                or tdr_norm < 0 or type(tdr_count) is not int or tdr_count < 0
                or type(readout_count) is not int or readout_count < 0):
            raise ValueError("missing actual pre-Mesh source diagnostics")
        observations.append({
            "read_sha256": data_sha256(loop.decoder_input(loop.last_features)),
            "score_sha256": data_sha256(logits),
            "registered_vocabulary": len(tokens),
            "tdr_norm": float(tdr_norm),
            "tdr_context_candidates": tdr_count,
            "readout_context_candidates": readout_count,
        })
        return tokens, logits, out, l5
    return observed


def _bind_calls(enabled, calls, observations, receipts):
    """Fail closed on a sham/improperly observed ablation."""
    if not calls or not len(calls) == len(observations) == len(receipts):
        raise ValueError("TDR proposal/distribution receipt inventory mismatch")
    for call, obs, receipt in zip(calls, observations, receipts):
        if (call["tick_before"] != receipt["tick_before"]
                or call["context_score_count"] != obs["tdr_context_candidates"]
                or obs["registered_vocabulary"] != receipt["vocabulary"]):
            raise ValueError("TDR source observation does not match native decoder receipt")
        if not enabled and (call["proposal_present"] or call["selected_tokens"]
                            or obs["tdr_norm"] != 0.0 or obs["tdr_context_candidates"]):
            raise ValueError("TDR-off retained native context")
        call.update(obs, eventful=receipt["eventful"])
    return {
        "proposal_calls": sum(c["proposal_present"] for c in calls),
        "nonzero_cue_calls": sum(c["tdr_norm"] > 0.0 for c in calls),
        "eventful_calls": sum(c["eventful"] for c in calls),
    }


def compare_first_decision(on, off):
    """Distinguish availability, changed read, changed raw scores and outcome.

    Interpret only the first target-free decision (the later free prefixes
    may differ). A missing on-arm cue is not evidence that TDR is redundant.
    """
    a, b = on["tdr_calls"][0], off["tdr_calls"][0]
    same_available = bool(a["eventful"] and b["eventful"])
    return {
        "on_cue_observed": a["tdr_norm"] > 0.0,
        "on_eventful": a["eventful"],
        "off_eventful": b["eventful"],
        "read_changed": (a["read_sha256"] != b["read_sha256"]) if same_available else None,
        "scores_changed": (a["score_sha256"] != b["score_sha256"]) if same_available else None,
        "argmax_changed": (on["raw_decisions"][0]["argmax"] != off["raw_decisions"][0]["argmax"])
                           if same_available else None,
        "on_exact_eos": on["completed_correct"],
        "off_exact_eos": off["completed_correct"],
    }


def run_paired_tdr_ablation(core, cases, *, expected_runtime_sha256,
                            max_tokens=8, max_physical_ticks=4096, max_seconds=120.0):
    """Return bounded matched free rollouts; never write a checkpoint or learn.

    A source/owner-bound diagnostic for short-answer cases, not a release
    gate. Run one disposable owner in an isolated process under the repository
    resource limiter. Time/tick budgets are checked before/after each bounded
    rollout, not a hard interruption of an in-progress tick.
    """
    from ziwago.evaluation.native_generation_probe import (
        _validate_cases, _native_clock, _observe_raw_eos,
        _validate_observed_rollout, score_raw_generation,
    )
    from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

    if (type(max_tokens) is not int or not 1 <= max_tokens <= 32
            or type(max_physical_ticks) is not int or max_physical_ticks < 1
            or type(max_seconds) not in (int, float) or not math.isfinite(max_seconds)
            or max_seconds <= 0):
        raise ValueError("invalid explicit TDR diagnostic budgets")
    cases = _validate_cases(cases)
    if len(cases) > 32 or any(
        any(m in c.prompt.lower() for m in ("in detail", "elaborate", "full paragraph", "two sentences"))
        for c in cases
    ):
        raise ValueError("bounded single-segment case inventory required")
    if core.moe_cortex.w_router.device.type != "cpu":
        raise ValueError("TDR diagnostic currently CPU-only")
    runtime = runtime_source_sha256()
    if expected_runtime_sha256 != runtime:
        raise ValueError("TDR diagnostic runtime source SHA-256 mismatch")
    if not core.dendritic_plateau_readout.col_to_tok:
        raise ValueError("TDR diagnostic requires a nonempty native dendritic bank")

    def owner_digest():
        return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))

    anchor = owner_digest()
    ids = list(core.spiking_language_loop.token_ids)
    initial_tdr = (("tdr_enabled" in vars(core)), core.tdr_enabled)
    start = time.monotonic()
    used = 0
    pairs = []
    for index, case in enumerate(cases):
        pair = {"case_id": case.case_id, "family_id": case.family_id}
        # Alternate order across cases; each arm starts from exact rollback.
        for enabled in ((True, False) if index % 2 == 0 else (False, True)):
            if (used >= max_physical_ticks or time.monotonic() - start >= max_seconds):
                raise TimeoutError("no partial paired TDR report")
            if owner_digest() != anchor:
                raise RuntimeError("pre-arm native owner drift")
            tick = _native_clock(core)
            try:
                with core.evaluation_context(strict_content=True):
                    core.tdr_enabled = enabled
                    calls, observations = [], []
                    with _observe_method(core, "_language_tdr_context_scores",
                                         _tdr_observer(core, enabled, calls)):
                        with _observe_raw_eos(core, strict=True) as receipts:
                            with _observe_method(core, "_language_token_distribution",
                                                 _distribution_observer(core, observations)):
                                result = core.pure_neural_generate_response(
                                    case.prompt, max_tokens=max_tokens, use_ngrams=False,
                                    beam_width=1, branch_factor=1, release_adaptation=False)
                    end_tick = _native_clock(core)
                    verified = _validate_observed_rollout(
                        core, case, result, receipts, start_tick=tick,
                        end_tick=end_tick, max_tokens=max_tokens,
                        recovery_cap=0, release_adaptation=False)
                    row = score_raw_generation(
                        case, result, eos_token_id=core.eos_token_id,
                        physical_ticks=end_tick - tick, max_tokens=max_tokens,
                        expected_vocab_count=len(ids))
                    row.update(verified)
                    row.update(_bind_calls(enabled, calls, observations, receipts))
                    row["tdr_calls"] = calls
                    row["actual_tdr_enabled"] = enabled
                    row["vocabulary_sha256"] = data_sha256(ids)
                    if list(core.spiking_language_loop.token_ids) != ids:
                        raise RuntimeError("native full vocabulary/order changed")
            finally:
                if (_native_clock(core) != tick or owner_digest() != anchor
                        or (("tdr_enabled" in vars(core)), core.tdr_enabled) != initial_tdr):
                    raise RuntimeError("paired TDR native owner rollback failed")
            used += row["physical_ticks"]
            if used > max_physical_ticks or time.monotonic() - start >= max_seconds:
                raise TimeoutError("no partial paired TDR report")
            pair["on" if enabled else "off"] = row
        pair["first_decision_comparison"] = compare_first_decision(pair["on"], pair["off"])
        pairs.append(pair)

    on_cue_pairs = sum(p["on"]["nonzero_cue_calls"] > 0 for p in pairs)
    return {
        "schema": "lane1.frontier.paired_tdr.v1",
        "status": "DIAGNOSTIC_NOT_ACCEPTED",
        "intervention_scope": "whole_tdr_route_context_and_dendritic_addressing",
        "runtime_source_sha256": runtime,
        "owner_sha256": anchor,
        "registered_vocabulary": len(ids),
        "pairs": pairs,
        "pair_count": len(pairs),
        "pairs_with_actual_nonzero_on_cue": on_cue_pairs,
        "on_exact_eos": sum(p["on"]["completed_correct"] for p in pairs),
        "off_exact_eos": sum(p["off"]["completed_correct"] for p in pairs),
        "physical_ticks": used,
        "seconds": time.monotonic() - start,
        "rollback_verified": True,
        "release_permitted": False,
    }
