"""CPU regressions: exact credit ownership, raw token ties and slot support.

The controlled language distributions below test the production entry points,
not trained language quality, G3 integration or GPU parity.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_v19_spiking_language import tiny_core
from test_coincidence_sll import _out
from test_scalable_unified_credit import _capture_learning
from test_trainer_handoff import StandIn, make_plan
from test_trace_first_trainer import tiny
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.flat import _native_ranked_indices
from ziwago.organism.native_slot_bundle import export_native_bundle, make_native_bundle
from ziwago.organism.trainer_handoff import HandoffError, data_sha256, export_module, make_candidate


def test_read_only_evaluation_refuses_pending_credit_without_consuming_it():
    core = tiny_core()
    try:
        core.moe_cortex = SparselyGatedCorticalMoE(2, 128, 64, seed=19)
        loop = core.spiking_language_loop = CoincidenceLanguageLoop(core.moe_cortex, seed=20)
        calls = _capture_learning(loop)
        out = _out()
        loop.predict(out, loop.token_ids)
        receipt = _PREDICTIONS[loop]
        start = core.chemistry.tick
        before = data_sha256(core.export_runtime_state())
        with pytest.raises(RuntimeError, match="outstanding SLL prediction credit"):
            with core.evaluation_context():
                pytest.fail("must reject before entering the transaction")
        with pytest.raises(RuntimeError, match="outstanding SLL prediction credit"):
            core.teacher_forced_likelihood("prompt", "reference")
        assert _PREDICTIONS[loop] is receipt
        assert core.chemistry.tick == start
        assert data_sha256(core.export_runtime_state()) == before
        # Consume the exact live receipt via the actual shared learn path (the
        # final local weight update is a stub, as in prediction-credit tests).
        assert loop.learn(out, 17, loop.token_ids) == {"updated": True}
        assert len(calls) == 1 and loop not in _PREDICTIONS
        before = data_sha256(core.export_runtime_state())
        with core.evaluation_context():
            pass
        assert data_sha256(core.export_runtime_state()) == before
    finally:
        core.close()


@pytest.mark.parametrize("ids", [[31, 7, 8, 9], [7, 31, 8, 9]])
def test_teacher_and_greedy_choose_same_native_column_on_exact_tie(ids):
    core = tiny_core()
    try:
        core.spiking_language_loop.ensure_tokens(ids)
        core.eos_token_id = 31
        scores = torch.ones(4)
        original = scores.clone()
        target = 7
        core._last_tdr_report = None
        def distribution(_q, prefix, pos, **_kwargs):
            core.spiking_language_loop.last_spike_nonzero = True
            core.last_token_evidence_trace.append({
                "position": pos, "prefix": list(prefix), "mesh_event_available": True,
                "argmax_token_id": ids[int(scores.argmax())], "channels": {},
            })
            out = SimpleNamespace(active_expert_names=("column-0",),
                                  gating_weights=torch.ones(1), combined_spikes=torch.ones(1),
                                  zone_event_frames=())
            return list(ids), scores, out, torch.zeros(64)

        with patch.object(core, "encode_text", side_effect=lambda text: [target] if text=="reference" else [5]), \
             patch.object(core, "compute_stimulus_vec64", return_value=torch.ones(64)/8), \
             patch.object(core, "_prepare_language_query", return_value=(torch.ones(64)/8, [], SimpleNamespace())), \
             patch.object(core, "_language_token_distribution", side_effect=distribution), \
             patch.object(core, "_son_firing_rates_from_output", return_value=torch.zeros(2)), \
             patch.object(core, "_son_prediction_errors_from_output", return_value=torch.zeros(2)), \
             patch.object(core, "_mark_fo_phrase_boundary", return_value=False), \
             patch.object(core.son_column, "observe_and_reflect_step", return_value=SimpleNamespace(son_free_energy_F=0.0)):
            teacher = core.teacher_forced_likelihood("prompt", "reference", top_k=1, native_trace_diagnostics=True)
            teacher2 = core.teacher_forced_likelihood("prompt", "reference", top_k=2)
            beam = core._synthesize_neural_beam_search(torch.zeros(64), torch.zeros(64),
                max_tokens=1, beam_width=1, branch_factor=1)[0]

        winner = ids[0]
        row = teacher["token_rank_trace"][0]
        assert teacher["predicted_token_ids"] == [winner]
        assert row["raw_eos"]["winner_token_id"] == winner
        assert row["target_rank_in_evaluated_distribution"] == ids.index(target) + 1
        assert row["top5_token_ids"] == ids
        assert row["correct_top1"] == row["correct_top_k"] == (winner==target)
        assert teacher2["token_rank_trace"][0]["correct_top_k"]
        assert teacher["termination"]["winner_token"] == winner
        assert beam["role_state_ids"] == [winner]
        assert beam["evidence_trace"][-1]["decision"]["selected_token_id"] == winner
        assert beam["eos_selected"] == (winner==31)
        assert beam["out_ids"] == ([] if winner==31 else [winner])
        assert torch.equal(scores, original)
    finally:
        core.close()


def test_native_topk_policy_preserves_strict_scores_and_full_vocabulary_ties():
    x = torch.tensor([2., 3., 3., 1., 3., -1.])
    assert _native_ranked_indices(x, 1) == [1]
    assert _native_ranked_indices(x, 2) == [1, 2]
    assert _native_ranked_indices(x, 5) == [1, 2, 4, 0, 3]
    assert _native_ranked_indices(torch.ones(50257), 5) == [0, 1, 2, 3, 4]


def _candidate(export, values):
    return make_candidate(export, {"w_projector": values}, learning_rule_id="bptt-v1",
        live_refinement_mode="chemistry_gain_only", pretrain_seconds=1., training_case_ids=["fit-0"])


@pytest.mark.parametrize("replacement,error", [(0., "erases a nonzero"), (1e-15, "L2-normalized")])
def test_module_candidate_rejects_erasure_or_near_extinction(replacement,error):
    source = StandIn()
    export = export_module(source, "decoder_sll", make_plan())
    w = export["base_weights"]["w_projector"].clone()
    w[:, 0] *= replacement
    with pytest.raises(HandoffError, match=error):
        _candidate(export, w)
    assert torch.equal(source.spiking_language_loop.w_projector, export["base_weights"]["w_projector"])


def test_existing_zero_column_can_remain_zero_or_gain_unit_normalized_knowledge():
    source = StandIn()
    source.spiking_language_loop.w_projector[:, 1].zero_()
    export = export_module(source, "decoder_sll", make_plan())
    base = export["base_weights"]["w_projector"]
    unchanged = _candidate(export, base.clone())
    assert unchanged["weights"]["w_projector"][:, 1].count_nonzero() == 0
    w = base.clone()
    w[1, 1] = 1.
    candidate = _candidate(export, w)
    assert torch.equal(candidate["weights"]["w_projector"], w)
    assert source.spiking_language_loop.w_projector[:, 1].count_nonzero() == 0


def test_native_whole_bundle_rejects_nonzero_column_erasure_before_stage(tiny):
    export = export_native_bundle(tiny)
    proposed = {slot: {name: tensor.clone() for name, tensor in weights.items()}
                for slot, weights in export["weights"].items()}
    proposed["decoder_sll"]["w_projector"][:, 0].zero_()
    with pytest.raises(HandoffError, match="erases a nonzero"):
        make_native_bundle(export, proposed, learning_rule_id="bptt-v1",
                           live_refinement_mode="chemistry_gain_only")
    assert export_native_bundle(tiny)["export_sha256"] == export["export_sha256"]
