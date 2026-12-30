"""Small interventions for native wave boundaries, independent of the color curriculum."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ziwago.organism.waking_memory import WakingMemory
from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair


def system(cap=12):
    from test_wake_stability import make_loop
    loop = make_loop()
    loop.w_projector.zero_()
    loop.w_projector[:8] = torch.eye(8)
    core = SimpleNamespace(chemistry=SimpleNamespace(is_awake=True),
                           spiking_language_loop=loop, eos_token_id=7)
    return core, WakingMemory(core, cap)


def pair(cue, *targets):
    return TokenizedDialogPair("cpu", [cue], list(targets))


def show(core, memory, example, *, silent=False):
    loop = core.spiking_language_loop
    wave = memory.begin(core, [example])
    for t in [*example.response_ids, core.eos_token_id]:
        loop.last_features = torch.eye(8, loop.d_features)[t]
        wave.observe(t, 0 if silent else 1, dict(updated=True, readout_applied_delta_norm=1.))
    return wave


def test_repair_a_lost_middle_token_without_moving_the_new_lesson_or_eos():
    core, memory = system()
    w = core.spiking_language_loop.w_projector
    assert show(core, memory, pair(10, 0, 1, 2)).finish()["skip"] == "no_interference"
    assert memory.report()["positions"] == 4
    second = show(core, memory, pair(11, 3, 4))
    w[1, 6] = 1.15
    before = w.clone()
    result = second.finish()
    assert result["lost"] == result["repaired"] == 1 and result["movement"] > 0
    assert w[1].argmax().item() == 1
    assert torch.equal(w[[3, 4, 7]], before[[3, 4, 7]])
    assert torch.equal(w[:, [0, 2, 3, 4, 5, 6, 7]], before[:, [0, 2, 3, 4, 5, 6, 7]])
    assert memory.report()["counts"]["installed"] == 1


def test_conflicting_stop_on_the_same_physical_input_abstains():
    core, memory = system()
    w = core.spiking_language_loop.w_projector
    show(core, memory, pair(10, 0)).finish()
    second = show(core, memory, pair(11, 1))
    w[7, 4] = 1.1
    before = w.clone()
    result = second.finish()
    assert result["skip"] == "unsafe_repair" and result["lost"] == 1
    assert torch.equal(w, before)


def test_current_and_incomplete_sequences_never_masquerade_as_old_success():
    core, memory = system(cap=4)
    show(core, memory, pair(10, 0)).finish()
    assert show(core, memory, pair(11, 2), silent=True).finish()["skip"] == "incomplete_credit"
    assert memory.report()["positions"] == 2
    assert show(core, memory, pair(11, 0, 1, 2, 3)).finish()["skip"] == "over_capacity"
    show(core, memory, pair(10, 2)).finish()
    assert memory.report()["sequences"] == 1
    assert next(iter(memory.records.values()))[1] == (2, 7)
    show(core, memory, pair(12, 4, 5)).finish()
    assert memory.report()["positions"] == 3 and memory.report()["sequences"] == 1
    with pytest.raises(ValueError, match="different organism"):
        memory.begin(system()[0], [pair(10, 0)])


def test_close_the_wave_on_sleep_or_missing_physical_positions():
    core, memory = system()
    incomplete = memory.begin(core, [pair(10, 1)])
    assert incomplete.finish()["skip"] == "incomplete_wave"
    interrupted = show(core, memory, pair(10, 1))
    core.chemistry.is_awake = False
    assert interrupted.finish()["skip"] == "inactive"
    assert not memory.records


def test_installed_weight_check_failure_is_transactional():
    from ziwago.organism import waking_memory

    core, memory = system()
    w = core.spiking_language_loop.w_projector
    show(core, memory, pair(10, 0)).finish()
    second = show(core, memory, pair(11, 1))
    w[0, 6] = 1.2
    before = w.clone()
    score = waking_memory._scores

    def fail_after_install(*args, **kwargs):
        if not torch.equal(w, before):
            raise RuntimeError("interrupted")
        return score(*args, **kwargs)

    with patch.object(waking_memory, "_scores", fail_after_install):
        with pytest.raises(RuntimeError, match="interrupted"):
            second.finish()
    assert torch.equal(w, before)
    assert memory.report()["sequences"] == 1


def test_native_flat_forwards_only_admitted_training_credit():
    from test_v19_spiking_language import tiny_core

    core = tiny_core()
    memory = WakingMemory(core)
    train = pair(1, 3, 4)
    other = TokenizedDialogPair("validation", [2], [6], split="test")
    opts = dict(waking_memory=memory, training_modules=["spiking"])
    for epoch in range(2):
        result = core.train_wave_with_neuromodulator_reward([train, other], wave_idx=epoch+1, **opts)
        assert result["pairs"] == 1
        assert result["waking_protection"]["positions_observed"] <= 3
    assert memory.report()["counts"]["waves"] == 2
    pin = memory.report()
    core.train_wave_with_neuromodulator_reward([other], **opts)
    core.train_wave_with_neuromodulator_reward([train], training_modules=["dendritic"], waking_memory=memory)
    with core.evaluation_context():
        core.train_wave_with_neuromodulator_reward([train], **opts)
    assert memory.report() == pin
    assert all(6 not in labels for _, labels in memory.records.values())
