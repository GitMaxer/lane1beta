"""Regression checks for the spike-only sensory path in both connectome modes."""
from __future__ import annotations

import torch

from docs.archive.connectome import ChemModulation, SpikingConnectome, make_preset


def _micro(*, spike_only: bool = True) -> SpikingConnectome:
    torch.manual_seed(271828)
    cfg = make_preset("micro", spike_only=spike_only, vocab_size=1024, eos_token_id=1023)
    model = SpikingConnectome(cfg)
    model.eval()
    return model


def _neutral() -> ChemModulation:
    return ChemModulation(ach=0.7, ne=0.3, da_phasic=0.0, ht=1.0, atp=1.0, ado=0.0)


def _same_logits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a, b)


def test_spike_only_silenced_first_zone_is_constant_in_mode_a_and_b_including_deliberation():
    model = _micro()
    assert model.cfg.spike_only is True
    model.zones[0].pool.silence_spikes = True
    ids = torch.tensor([[42, 917]], dtype=torch.long)
    chem = _neutral()

    with torch.no_grad():
        mode_a, _, _ = model.forward_sequence(ids, chem=chem)
        expected = model.out_bias.reshape(1, 1, -1).expand_as(mode_a)
        assert torch.equal(mode_a, expected)

        for token_id in (42, 917):
            logits, _, info = model.step_live(
                token_id, model.init_state(1, chem=chem), chem=chem,
                allow_deliberation=True,
            )
            assert torch.equal(logits[0], model.out_bias)
            assert info["delib_ticks"] > 1


def test_spike_only_normal_path_distinguishes_inputs():
    model = _micro()
    with torch.no_grad():
        logits, _, _ = model.forward_sequence(torch.tensor([[42, 917]]), chem=_neutral())
    assert not _same_logits(logits[0, 0], logits[0, 1])


def test_checkpoint_new_and_legacy_sensory_path_semantics():
    current = _micro()
    new_payload = current.export_checkpoint()
    restored_new = SpikingConnectome.from_checkpoint(new_payload)
    assert restored_new.cfg.spike_only is True

    legacy = _micro(spike_only=False)
    legacy_payload = legacy.export_checkpoint()
    legacy_payload["config"].pop("spike_only")
    restored_legacy = SpikingConnectome.from_checkpoint(legacy_payload)
    assert restored_legacy.cfg.spike_only is False

    ids = torch.tensor([[42, 917]], dtype=torch.long)
    with torch.no_grad():
        new_logits, _, _ = restored_new.forward_sequence(ids, chem=_neutral())
        old_logits, _, _ = restored_legacy.forward_sequence(ids, chem=_neutral())
    assert not _same_logits(new_logits[0, 0], new_logits[0, 1])
    assert not _same_logits(old_logits[0, 0], old_logits[0, 1])
    restored_legacy.migrate_spike_only()
    assert restored_legacy.cfg.spike_only
    restored_legacy.zones[0].pool.silence_spikes = True
    assert torch.equal(restored_legacy.forward_sequence(ids)[0], restored_legacy.out_bias.expand(1, 2, -1))
