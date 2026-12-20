import torch

from ziwago.cognition.language.syntax import BA44AttractorSyntaxBridge


def _case_fixture():
    bridge = BA44AttractorSyntaxBridge(d_vec=64, seed=91)
    pieces = {
        1: "The",
        2: " company",
        3: " who's",
        4: " stated",
        5: " goals",
        6: " include",
        7: " he",
    }
    bridge.clause_marker_id_sets["who"] = {3}
    bridge.clause_marker_primary_ids["who"] = 3

    def token_vector(token_id):
        vector = torch.zeros(64)
        vector[(int(token_id) * 7) % 64] = 1.0
        return vector

    return bridge, pieces, token_vector


def test_relative_clause_pop_bias_uses_frame_valency_without_punctuation():
    bridge, pieces, token_vector = _case_fixture()
    prefix = [1, 2, 3, 4, 5]
    stimulus = torch.zeros(64)
    stimulus[0] = 1.0

    context, frame = bridge.snn_frame_context(
        stimulus, prefix, pieces.__getitem__, token_vector)

    assert frame["stack_depth"] == 1
    assert frame["parent_frame_open"] is True
    assert frame["closure_ready"] is True

    base_logits = torch.zeros(2)
    adjusted, report = bridge.modulate_snn_candidates(
        stimulus,
        prefix,
        [6, 7],
        base_logits,
        pieces.__getitem__,
        token_vector,
        frame_state=frame,
        active_context=context,
    )

    assert report["candidate_bias_applied"] is True
    assert report["punctuation_pop_gate"] is False
    assert report["pop_candidate_count"] == 1
    assert adjusted[0] > adjusted[1]
    assert not torch.equal(adjusted, base_logits)


def test_large_candidate_pool_reports_skipped_bias_but_keeps_frame_state():
    bridge, pieces, token_vector = _case_fixture()
    prefix = [1, 2, 3, 4, 5]
    stimulus = torch.zeros(64)
    stimulus[0] = 1.0
    context, frame = bridge.snn_frame_context(
        stimulus, prefix, pieces.__getitem__, token_vector)

    adjusted, report = bridge.modulate_snn_candidates(
        stimulus,
        prefix,
        list(range(bridge.SNN_SYNTAX_CANDIDATE_BUDGET + 1)),
        torch.zeros(bridge.SNN_SYNTAX_CANDIDATE_BUDGET + 1),
        pieces.__getitem__,
        token_vector,
        frame_state=frame,
        active_context=context,
    )

    assert report["candidate_bias_applied"] is False
    assert report["candidate_bias_skip_reason"] == "candidate_budget"
    assert report["candidate_budget"] == bridge.SNN_SYNTAX_CANDIDATE_BUDGET
    assert report["closure_ready"] is True
    assert torch.equal(adjusted, torch.zeros_like(adjusted))
