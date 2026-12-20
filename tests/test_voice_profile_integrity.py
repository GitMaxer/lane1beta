"""Equal-size readout matrices for different feature maps are incompatible."""
from types import SimpleNamespace
import pytest
import torch

from tools import mesh_voice as voice
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop


def _voice(loop_class):
    moe = SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64)
    loop = loop_class(moe)
    return SimpleNamespace(spiking_language_loop=loop, tokenizer_sha256="bpe",
                           dendritic_plateau_readout=SimpleNamespace())


def _model(architecture=None):
    data = dict(format="mesh-voice-1", cfg=dict(recovery=6), frozen="E/T/Z/R",
                tokenizer="bpe", ids=[1, 2], W=torch.ones(516, 2),
                memory={k:torch.zeros(1) for k in voice.BANK})
    if architecture is not None:
        data.update(format="mesh-voice-2", architecture_id=architecture)
    return data


@pytest.fixture(autouse=True)
def freeze_identity(monkeypatch):
    monkeypatch.setattr(voice, "frozen", lambda c: "E/T/Z/R")


def test_v1_population_load_and_cross_profile_rejection():
    old, new = _voice(SpikingLanguageLoop), _voice(CoincidenceLanguageLoop)
    voice.restore(old, _model(), "native")
    assert old.spiking_language_loop.token_ids == [1, 2]
    with pytest.raises(ValueError,match="representation"):
        voice.restore(new, _model(), "native")
    assert new.spiking_language_loop.token_ids == []
    with pytest.raises(ValueError,match="representation"):
        voice.restore(old, _model(CoincidenceLanguageLoop.ARCHITECTURE), "native")


def test_v2_temporal_controls_never_replace_weights():
    model = _model(CoincidenceLanguageLoop.ARCHITECTURE)
    for mode in ("first-event","full-window"):
        new = _voice(CoincidenceLanguageLoop)
        voice.restore(new, model, mode)
        assert new.spiking_language_loop.stop_on_zonal_event is (mode == "first-event")
        torch.testing.assert_close(new.spiking_language_loop.w_projector,model["W"])


def test_wrong_profile_ablation_rejected_before_weights():
    old = _voice(SpikingLanguageLoop)
    with pytest.raises(ValueError,match="coincidence"):
        voice.restore(old,_model(),"no-history")
    assert old.spiking_language_loop.token_ids == []


def test_v3_bindings_follow_bank_and_can_be_ablated_without_touching_w():
    from ziwago.cognition.language.contrast_memory import ContrastMemory

    profile = _model(CoincidenceLanguageLoop.ARCHITECTURE)
    profile["format"] = "mesh-voice-3"
    bank = profile["memory"]["w_ca3_attractors"] = torch.eye(3)
    profile["contrast"] = ContrastMemory.fit(
        bank, [(0, "City A", "City B", bank[2])], bind_context=True).state_dict()
    core = _voice(CoincidenceLanguageLoop)
    voice.restore(core, profile, "native")
    assert torch.equal(core.ca3_contrast_memory.transmit(0, "City C", bank[0])[0], bank[2])
    core.last_cue_support = {"missing": 1.0}
    voice.restore(core, profile, "no-contrast")
    assert core.ca3_contrast_memory is None and core.last_cue_support is None
    assert torch.equal(core.spiking_language_loop.w_projector, profile["W"])
    voice.restore(core, profile, "native")
    voice.restore(core, _model(CoincidenceLanguageLoop.ARCHITECTURE), "native")
    assert core.ca3_contrast_memory is None
    profile["memory"]["w_ca3_attractors"] = bank.roll(1, dims=0)
    fresh = _voice(CoincidenceLanguageLoop)
    with pytest.raises(ValueError, match="CA3 row"):
        voice.restore(fresh, profile, "native")
    assert not fresh.spiking_language_loop.token_ids
