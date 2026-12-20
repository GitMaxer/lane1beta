"""Regression checks for pathway credit, predictive readout, and content/form review."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from test_v19_spiking_language import tiny_core
from ziwago.cognition.language.content_form import ContentFormComposer, RoleFiller
from ziwago.cognition.language.pathway_credit import (
    learn_response_credit, response_reward,
)
from ziwago.cognition.language.predictive_readout import PredictiveCodingCorticalReadout
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer


def _state_batch():
    prev2 = torch.tensor([0, 1])
    prev1 = torch.tensor([2, 3])
    cur = torch.tensor([4, 5])
    topic = F.normalize(torch.arange(1, 129, dtype=torch.float32).reshape(2, 64), dim=1)
    l5 = F.normalize(torch.arange(129, 257, dtype=torch.float32).reshape(2, 64), dim=1)
    return prev2, prev1, cur, topic, l5


def _expected_batch_columns(model, batch, targets, lr):
    prev2, prev1, cur, topic, l5 = batch
    targets = torch.as_tensor(targets, dtype=torch.long)
    z = model.build_state_vectors_batch(prev2, prev1, cur, topic, l5)
    unique, inverse = torch.unique(targets, sorted=True, return_inverse=True)
    w_sub = model.w_readout.index_select(1, unique)
    probs = torch.softmax((z @ w_sub) * 10.0, dim=-1)
    error = -probs
    error.scatter_add_(1, inverse.unsqueeze(1), torch.ones_like(inverse, dtype=error.dtype).unsqueeze(1))
    idf = (1.0 / model.token_freq_hits.index_select(0, unique).clone().pow(0.22)).unsqueeze(0)
    scale = lr / (max(1, z.shape[0]) / 16.0) ** 0.5
    return unique, F.normalize(w_sub + (z.t() @ error) * scale * idf, p=2, dim=0)


def test_response_reward_never_gives_eos_credit_without_content_similarity():
    assert response_reward([], [11, 12, 13], True) == -1.0
    assert response_reward([11], [11, 12], True) == 0.0
    assert response_reward([11], [11, 12], False) == pytest.approx(-0.25)
    assert response_reward([11, 12], [11, 12], True) == 1.0


def test_legacy_pathway_credit_is_retired_for_unified_mesh():
    core = tiny_core()
    core.chemistry_path_policy_weights = torch.zeros(4, 3)
    before = core.chemistry_path_policy_weights.clone()
    result = learn_response_credit(core, "prompt", [1], seed=3, budget=2)
    assert result["status"] == "retired_single_mesh_decoder"
    assert result["weights_updated"] is False
    torch.testing.assert_close(core.chemistry_path_policy_weights, before)


def test_predictive_state_shapes_are_checked_and_inputs_align_to_model_dtype():
    model = PredictiveCodingCorticalReadout(vocab_size=16)
    prev2, prev1, cur, topic, l5 = _state_batch()
    z = model.build_state_vectors_batch(
        prev2.to(torch.int32), prev1, cur, topic.double(), l5.double())
    assert z.shape == (2, 256) and z.dtype == torch.float32
    with pytest.raises(ValueError, match="topic_vecs64 must have shape"):
        model.build_state_vectors_batch(prev2, prev1, cur, topic[:, :63], l5)
    with pytest.raises(ValueError, match="same batch size"):
        model.build_state_vectors_batch(prev2, prev1[:1], cur, topic, l5)


def test_batch_idf_uses_preupdate_frequency_for_first_observation():
    model = PredictiveCodingCorticalReadout(vocab_size=16, seed=12)
    batch = _state_batch()
    targets = torch.tensor([7, 8])
    lr = 0.08
    columns, expected = _expected_batch_columns(model, batch, targets, lr)
    model.train_predictive_coding_step_on_batch(*batch[:3], targets, *batch[3:], lr=lr)
    torch.testing.assert_close(model.w_readout.index_select(1, columns), expected,
                               rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(model.token_freq_hits[targets], torch.full((2,), 2.0))
    assert model.total_pc_updates == 2


def test_counterfactual_idf_uses_prior_counts_and_auxiliary_precision_is_explicit():
    model = PredictiveCodingCorticalReadout(vocab_size=16, seed=15)
    topic = F.normalize(torch.arange(1, 65, dtype=torch.float32), dim=0)
    l5 = F.normalize(torch.arange(65, 129, dtype=torch.float32), dim=0)
    candidates = [4, 5, 6]
    target = 5
    z = model.build_state_vectors_batch(torch.tensor([0]), torch.tensor([1]),
                                        torch.tensor([2]), topic[None], l5[None])
    columns = torch.tensor(candidates)
    w_sub = model.w_readout.index_select(1, columns)
    auxiliary = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    logits = (z @ w_sub).squeeze(0) * 2.2 + auxiliary.float()
    error = -torch.softmax(logits, dim=0)
    error[candidates.index(target)] += 1.0
    idf = 1.0 / model.token_freq_hits.index_select(0, columns).clone().pow(0.22)
    expected = F.normalize(w_sub + z.t() @ error.unsqueeze(0) * 0.04 * idf.unsqueeze(0), dim=0)

    model.train_counterfactual_candidate_step(
        0, 1, 2, target, topic, l5, candidates, auxiliary, lr=0.04)
    torch.testing.assert_close(model.w_readout.index_select(1, columns), expected,
                               rtol=1e-6, atol=1e-7)
    assert float(model.token_freq_hits[target]) == 2.0
    assert model.total_pc_updates == 1


def _one_slot_composer(**kwargs):
    mux = ThetaGammaSpikingPhaseMultiplexer(
        d_vec=8, n_gamma_slots=3, bins_per_gamma=12, value_scale=0.5)
    return ContentFormComposer(d_vec=8, n_gamma_slots=3, bins_per_gamma=12,
                              enabled=True, multiplexer=mux, **kwargs)


def test_content_form_rejects_integer_token_id_sequences_as_embeddings():
    with pytest.raises(TypeError, match="not tokenizer IDs"):
        ContentFormComposer.build_role_dictionary_from_bindings(
            {"filler": "role"}, lambda _label: [123, 987], d_vec=8)


def test_content_form_empty_labels_and_silent_vectors_cannot_pass_recovery():
    composer = _one_slot_composer(recovery_threshold=0.0)
    q = torch.zeros(8)
    label, score = composer._recover(q, {"": torch.ones(8), "filler": torch.ones(8)})
    assert label is None and score == -1.0
    label, _ = composer._recover(torch.ones(8), {"": torch.ones(8)})
    assert label is None


def test_content_form_dynamic_roles_roundtrip_without_replacing_shared_multiplexer():
    composer = _one_slot_composer(allow_dynamic_roles=True)
    vector = torch.zeros(8)
    vector[2] = 0.25
    role = "CUSTOM_CAUSE_ROLE"
    vocabulary = {role: {"serine": vector.clone()}}
    filler = RoleFiller(role, "serine", vector, "observed_episode")
    result = composer.compose([filler], vocabulary, lambda content: content[role])
    assert result["composed"] and result["content"] == {role: "serine"}

    restored = _one_slot_composer()
    shared_mux = restored.multiplexer
    restored.load_state_dict(composer.export_state_dict())
    assert restored.allow_dynamic_roles is True
    assert restored.multiplexer is shared_mux
    assert restored.multiplexer.n_gamma_slots == 3
    assert restored.multiplexer.bins_per_gamma == 12


class _MissingRoleMultiplexer(ThetaGammaSpikingPhaseMultiplexer):
    def decode_roles_from_theta_spike_train(self, spike_raster, *, return_report=False):
        decoded, report = super().decode_roles_from_theta_spike_train(
            spike_raster, return_report=True)
        decoded.pop(self.ROLE_SLOT_NAMES[0])
        report["roles"].pop(self.ROLE_SLOT_NAMES[0])
        return (decoded, report) if return_report else decoded


class _NonFiniteRoleMultiplexer(ThetaGammaSpikingPhaseMultiplexer):
    def decode_roles_from_theta_spike_train(self, spike_raster, *, return_report=False):
        decoded, report = super().decode_roles_from_theta_spike_train(
            spike_raster, return_report=True)
        decoded[self.ROLE_SLOT_NAMES[0]].fill_(float("nan"))
        return (decoded, report) if return_report else decoded


def test_content_form_returns_explicit_refusals_for_bad_multiplexer_outputs():
    vector = torch.zeros(8)
    vector[0] = 0.25
    filler = RoleFiller(ContentFormComposer.ROLE_SLOT_NAMES[0], "agent", vector)
    vocabulary = {filler.role: {"agent": vector}}
    for mux_cls, reason in ((_MissingRoleMultiplexer, "multiplexer_missing_role"),
                            (_NonFiniteRoleMultiplexer, "decoded_non_finite")):
        mux = mux_cls(d_vec=8, n_gamma_slots=3, bins_per_gamma=12)
        composer = ContentFormComposer(d_vec=8, enabled=True, multiplexer=mux)
        result = composer.compose([filler], vocabulary, lambda content: content[filler.role])
        assert result["composed"] is False
        assert result["reason"] == reason
