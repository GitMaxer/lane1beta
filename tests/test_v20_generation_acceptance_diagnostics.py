from ziwago.evaluation.gates import _case_result, _response_text


def test_passive_grounding_failure_is_not_reported_as_refusal():
    generated = {
        "pure_weight_generated_response": "....... and..",
        "grounded": False,
        "generation_verification": {
            "grounded": False,
            "enforced": False,
            "role": "passive_diagnostic_only",
        },
        "model_prediction_uncertain": True,
        "generation_route": "beam_decoder",
        "generation_finish_reason": "no_mesh_event",
        "generated_tokens_count": 1,
        "selected_surface_token_ids": [42],
        "token_evidence_trace": [{
            "position": 0,
            "prefix": [],
            "mesh_event_available": False,
            "decision_status": "no_mesh_event",
            "spike_count": 0.0,
            "l5_norm": 0.0,
            "decision": {"status": "no_mesh_event", "committed": False},
        }],
    }

    text, clarification = _response_text(generated)
    assert text == "....... and.."
    assert clarification is False

    row = _case_result(
        {"id": "case", "prompt": "Who?", "expected": ["James Watson"], "forbidden": []},
        generated,
    )
    assert row["clarification"] is False
    assert row["substantive"] is False
    assert row["passed"] is False
    assert row["generation_diagnostics"]["generation_finish_reason"] == "no_mesh_event"
    assert row["generation_diagnostics"]["token_trace_head"][0]["decision_status"] == "no_mesh_event"


def test_enforced_empty_grounding_gate_is_reported_as_abstention():
    generated = {
        "pure_weight_generated_response": "",
        "grounded": False,
        "generation_verification": {"grounded": False, "enforced": True},
    }
    assert _response_text(generated) == ("", True)


def test_uncertainty_flag_alone_does_not_count_as_user_facing_clarification():
    generated = {
        "pure_weight_generated_response": "A short answer.",
        "model_prediction_uncertain": True,
    }
    assert _response_text(generated) == ("A short answer.", False)
