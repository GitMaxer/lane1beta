from __future__ import annotations

import pytest

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def _online_learning_probe():
    core = object.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    core.learning_enabled = True
    core.online_learning_enabled = True
    core.external_online_learning_allowed = False
    core.external_online_learning_passes = 1
    core._evaluation_depth = 0
    core.encode_text = lambda _text: [1, 2, 3, 4]
    core.train_calls = []
    core.train_wave_with_neuromodulator_reward = (
        lambda pairs, wave_idx: core.train_calls.append((pairs, wave_idx)))
    return core


def test_online_user_learning_is_off_until_explicit_runtime_opt_in():
    core = _online_learning_probe()

    assert core._online_dopamine_imprint_from_user(
        "Remember that the Moon orbits Earth") == 0
    assert core.train_calls == []

    core.configure_online_learning(enabled=True, passes=3)
    assert core._online_dopamine_imprint_from_user(
        "Remember that the Moon orbits Earth") == 4
    assert len(core.train_calls) == 3
    assert all(wave_idx == 1 for _pairs, wave_idx in core.train_calls)


def test_online_user_learning_and_policy_changes_are_blocked_during_evaluation():
    core = _online_learning_probe()
    core.configure_online_learning(enabled=True, passes=2)
    core._evaluation_depth = 1

    assert core._online_dopamine_imprint_from_user(
        "Remember that the Moon orbits Earth") == 0
    assert core.train_calls == []
    with pytest.raises(RuntimeError, match="during evaluation"):
        core.configure_online_learning(enabled=False)


@pytest.mark.parametrize("name", ["beam_width", "branch_factor"])
def test_public_generation_rejects_out_of_range_beam_controls(name):
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.trainer_handoff import data_sha256
    core = tiny_core()
    before = data_sha256(core.export_runtime_state())
    with pytest.raises(ValueError, match=r"\[1, 8\]"):
        core.pure_neural_generate_response("question", **{name: 9})
    assert data_sha256(core.export_runtime_state()) == before
