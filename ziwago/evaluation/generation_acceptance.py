"""Stable failure classification and acceptance predicates for generation probes."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List


FAILURE_CLASSES = (
    "action_deferred",
    "generation_not_started",
    "non_neural_response_route",
    "epistemic_predecode_abstention",
    "semantic_sanitizer_abstention",
    "grounding_gate",
    "ungrounded_output",
    "empty_shortlist",
    "eos_failure",
    "zero_features",
    "channel_conflict",
    "generation_exception",
    "content_mismatch",
    "other_generation_failure",
)


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").casefold()).strip()


def accepted_answer(case: Dict[str, Any], answer: str, grounded: bool) -> bool:
    """Acceptance is grounded exact reference or grounded coverage of all concepts."""
    if not grounded:
        return False
    generated = normalize_text(answer)
    reference = normalize_text(case.get("reference", case.get("response", "")))
    if reference and generated == reference:
        return True
    concepts = case.get("expected_concepts") or []
    if isinstance(concepts, str):
        concepts = [concepts]
    normalized = [normalize_text(concept) for concept in concepts if normalize_text(concept)]
    return bool(normalized) and all(concept in generated for concept in normalized)


def classify_failure(*, accepted: bool, exception: str = "", empty_shortlist: bool = False,
                     eos_stopped: bool = False, zero_features: bool = False,
                     channel_conflict: bool = False, grounded: bool = False,
                     generation_attempted: bool = True,
                     action_deferred: bool = False,
                     grounding_enforced: bool = False,
                     generation_route: str = "",
                     generation_kind: str = "") -> List[str]:
    """Return every evidenced refusal/failure cause in fixed diagnostic priority."""
    if accepted:
        return []
    causes: List[str] = []
    if exception:
        causes.append("generation_exception")
    if generation_route == "predecode_epistemic_clarification":
        causes.append("epistemic_predecode_abstention")
    elif generation_route == "postdecode_semantic_sanitizer_clarification":
        causes.append("semantic_sanitizer_abstention")
    if (not generation_attempted and (generation_kind or generation_route in {
            "user_identity_recording", "assistant_history_recall", "identity_query",
            "source_assertion_recording", "counterfactual_model_surface",
            "world_graph_isomorphism", "world_graph_rendering_fallback",
            "episodic_memory_recall"})):
        causes.append("non_neural_response_route")
    if action_deferred:
        causes.append("action_deferred")
    else:
        if not generation_attempted:
            causes.append("generation_not_started")
        else:
            if empty_shortlist:
                causes.append("empty_shortlist")
            if zero_features:
                causes.append("zero_features")
            if channel_conflict:
                causes.append("channel_conflict")
            if not eos_stopped:
                causes.append("eos_failure")
        if not grounded:
            if grounding_enforced or not generation_attempted:
                causes.append("grounding_gate")
            else:
                causes.append("ungrounded_output")
    if not causes:
        causes.append("content_mismatch")
    # This is a defensive invariant for new failure modes: every failed case
    # remains counted instead of disappearing from the acceptance report.
    return [cause for cause in FAILURE_CLASSES if cause in causes] or ["other_generation_failure"]
