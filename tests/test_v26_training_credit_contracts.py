from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from test_v19_spiking_language import small_moe, tiny_core
from ziwago.app.data import TokenizedDialogPair
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.integrated import IntegrationConfig


def _integrated_core():
    core = tiny_core()
    core.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1))
    return core


def test_training_rejects_ids_outside_loaded_vocabulary_before_any_write():
    core = _integrated_core()
    life = core.life
    before = {
        "pairs": core.total_pairs_trained,
        "tokens": core.total_tokens_trained,
        "reward_events": life.reward_events,
        "reward_baseline": life.reward_baseline,
        "readout_tokens": list(core.dendritic_plateau_readout.col_to_tok),
        "mesh_tokens": list(core.spiking_language_loop.token_ids),
        "memory_records": len(core.language_memory_records),
    }

    invalid_pairs = [
        TokenizedDialogPair("v26-oov-stimulus", [60_000, 3], [1, 2]),
        TokenizedDialogPair("v26-oov-target", [1, 3], [60_000, 2]),
    ]
    for pair in invalid_pairs:
        with pytest.raises(ValueError, match="outside the loaded vocabulary"):
            core.train_wave_with_neuromodulator_reward([pair])

    assert core.total_pairs_trained == before["pairs"]
    assert core.total_tokens_trained == before["tokens"]
    assert life.reward_events == before["reward_events"]
    assert life.reward_baseline == before["reward_baseline"]
    assert list(core.dendritic_plateau_readout.col_to_tok) == before["readout_tokens"]
    assert list(core.spiking_language_loop.token_ids) == before["mesh_tokens"]
    assert len(core.language_memory_records) == before["memory_records"]


def test_replay_uses_current_target_loss_physical_input_and_target_receipt():
    core = _integrated_core()
    life = core.life
    loop = core.spiking_language_loop
    loop.last_loss = 2.0
    losses = [0.25, 2.0, None]
    calls = []

    def controlled_learn(cortical_out, target_token, *_args, **_kwargs):
        index = len(calls)
        loss = losses[index]
        calls.append((int(target_token), loss))
        if loss is not None:
            loop.last_loss = float(loss)
            loop.total_updates += 1
            return {"loss": float(loss), "updated": True, "mesh_winner_count": 1}
        # Deliberately leave loop.last_loss at the previous token's value.
        return {"loss": None, "updated": False, "mesh_winner_count": 0,
                "skip_reason": "no_mesh_winner_event"}

    loop.learn = controlled_learn
    credit_calls = []
    record_credit = life.record_credit

    def capture_credit(core_arg, cue, cortical_out, loss, **kwargs):
        credit_calls.append((cue.detach().clone(), loss, dict(kwargs["learning_receipt"]),
                             cortical_out.presented_input.detach().clone(), life.confidence))
        return record_credit(core_arg, cue, cortical_out, loss, **kwargs)

    life.record_credit = capture_credit
    pair = TokenizedDialogPair("v26-credit", [1, 3], [1, 2])
    report = core.train_wave_with_neuromodulator_reward(
        [pair], training_modules=["spiking", "hippocampus"])

    assert calls == [(1, 0.25), (2, 2.0), (core.eos_token_id, None)]
    assert len(credit_calls) == 3
    assert len(life.replay) == 2  # Eventless EOS creates no stale-loss replay item.
    for replay, (cue, loss, receipt, actual_input, confidence) in zip(
            life.replay, credit_calls[:2]):
        torch.testing.assert_close(cue, actual_input)
        torch.testing.assert_close(replay["cue"], actual_input)
        assert replay["learning_receipt"] == receipt
        assert receipt["cue_source"] == "mesh_presented_input"
        assert replay["base_priority"] == pytest.approx(loss + 1.0 - confidence)
    assert [entry["learning_receipt"]["target_token_id"] for entry in life.replay] == [1, 2]
    assert [entry["learning_receipt"]["prefix_ids"] for entry in life.replay] == [[], [1]]

    receipts = report["pair_training_statuses"][0]["token_credit_receipts"]
    assert [item["target_token_id"] for item in receipts] == [1, 2, core.eos_token_id]
    assert [item["prefix_ids"] for item in receipts] == [[], [1], [1, 2]]
    assert [item["loss"] for item in receipts] == [0.25, 2.0, None]
    assert [item["loss_status"] for item in receipts] == ["scored", "scored", "eventless"]

    episode = life.hippo.episodic.episodes[-1]
    assert episode[3] == pytest.approx(0.0)
    stored_receipt = episode[5]["learning_receipt"]
    assert stored_receipt["target_token_id"] == core.eos_token_id
    assert stored_receipt["loss_status"] == "eventless"
    assert stored_receipt["loss"] is None


def test_hippocampus_only_does_not_replay_historical_spiking_loss():
    core = _integrated_core()
    core.spiking_language_loop.last_loss = 4.25
    core.spiking_language_loop.ensure_tokens(sorted(core._id_to_token_raw))
    pair = TokenizedDialogPair("v26-hippo-only", [1, 3], [1, 2])

    report = core.train_wave_with_neuromodulator_reward(
        [pair], training_modules=["hippocampus"])

    assert core.life.replay == []
    assert core.life.hippo.episodic.episodes[-1][3] == pytest.approx(0.0)
    receipts = report["pair_training_statuses"][0]["token_credit_receipts"]
    assert [item["loss_status"] for item in receipts] == [
        "not_computed_by_scope", "not_computed_by_scope", "not_computed_by_scope"]
    assert all(item["loss"] is None for item in receipts)


def test_disabled_spiking_learning_never_returns_previous_target_loss():
    core = tiny_core()
    loop = core.spiking_language_loop
    loop.last_loss = 9.5
    loop.learning_enabled = False

    result = loop.learn(SimpleNamespace(), target_token=1)

    assert result["loss"] is None
    assert result["loss_status"] == "not_updated"
    assert loop.last_loss == pytest.approx(9.5)  # History may remain telemetry, not current credit.


def test_learning_telemetry_separates_raw_proposals_from_applied_deltas():
    loop = SpikingLanguageLoop(small_moe(selective=True), seed=31)
    loop.ensure_tokens([1, 2])
    _, cortical_out = loop.step(torch.eye(8)[2], [1, 2])
    before = {
        "projector": loop.w_projector.clone(),
        "temporal": loop.temporal_encoder.clone(),
        "mesh_vector": loop.mesh_vector_encoder.clone(),
    }

    result = loop.learn(cortical_out, 2, [1, 2], task_modulation=1.5)

    assert result["updated"]
    assert result["readout_applied_delta_norm"] == pytest.approx(
        float((loop.w_projector - before["projector"]).norm()), rel=1e-6)
    assert result["temporal_encoder_applied_delta_norm"] == pytest.approx(
        float((loop.temporal_encoder - before["temporal"]).norm()), rel=1e-6)
    assert result["mesh_vector_encoder_applied_delta_norm"] == pytest.approx(
        float((loop.mesh_vector_encoder - before["mesh_vector"]).norm()), rel=1e-6)
    assert result["temporal_encoder_update_norm"] >= result[
        "temporal_encoder_applied_delta_norm"]
    assert result["mesh_vector_encoder_update_norm"] >= result[
        "mesh_vector_encoder_applied_delta_norm"]
