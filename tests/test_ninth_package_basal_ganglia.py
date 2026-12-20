import os

import pytest
import torch

from ziwago.action.basal_ganglia import BasalGanglia
from ziwago.config import BasalGangliaCfg, PathologyCfg
from ziwago.cortex.column import _advance_pathology_state, _new_pathology_state


def _selector(**overrides):
    cfg = BasalGangliaCfg(
        n_actions=3, a0=0.1, k_stn=0.0, sigma_ddm=0.0, leak=0.0,
        alpha_rl=0.1, **overrides)
    bg = BasalGanglia(cfg, seed=23)
    bg.w_go.zero_()
    bg.w_nogo.zero_()
    bg.w_go[0, 0] = 1.0
    return bg


def test_committed_choice_resets_accumulator_and_reports_latency_and_value():
    bg = _selector()
    out = bg.step(torch.tensor([1.0, 0.0, 0.0]), ox=0.0, ado=0.0, ht=0.0)

    assert out.decided
    assert out.action.shape == (1,)
    assert out.action.dtype == torch.long
    assert out.action.tolist() == [0]
    assert out.decision_ms == pytest.approx(1.0)
    assert out.value.shape == (1,)
    assert out.value.item() == pytest.approx(0.0)
    torch.testing.assert_close(bg.acc, torch.zeros_like(bg.acc))
    assert bg._last_action == 0


def test_reward_updates_only_committed_action_even_for_square_weights():
    bg = _selector()
    ctx = torch.tensor([1.0, 0.0, 0.0])
    out = bg.step(ctx, ox=0.0, ado=0.0, ht=0.0)
    assert out.decided
    before_go = bg.w_go.clone()
    before_nogo = bg.w_nogo.clone()

    delta = bg.reward(r=1.0, ctx_mean=ctx, da=1.0, ado=0.0)

    assert delta == pytest.approx(1.0)
    assert torch.count_nonzero(bg.w_go[1:]) == 0
    assert torch.count_nonzero(bg.w_nogo[1:]) == 0
    assert not torch.equal(bg.w_go[0], before_go[0])
    assert not torch.equal(bg.w_nogo[0], before_nogo[0])
    assert bg._last_action is None


def test_context_width_is_fixed_after_first_use_instead_of_silent_reinit():
    bg = _selector()
    bg.step(torch.ones(3), ox=0.0, ado=0.0, ht=0.0)
    bg.w_go[0, 0] = 0.73

    with pytest.raises(ValueError, match="refusing to discard learned"):
        bg.step(torch.ones(4), ox=0.0, ado=0.0, ht=0.0)
    assert bg.w_go[0, 0].item() == pytest.approx(0.73)


def test_context_reinitialization_uses_constructor_seed():
    cfg = BasalGangliaCfg(n_actions=3)
    first = BasalGanglia(cfg, seed=5)
    second = BasalGanglia(cfg, seed=5)
    third = BasalGanglia(cfg, seed=6)
    context = torch.ones(5)

    first._prepare_context(context)
    second._prepare_context(context)
    third._prepare_context(context)

    torch.testing.assert_close(first.w_go, second.w_go)
    assert not torch.equal(first.w_go, third.w_go)


def test_batched_context_is_rejected_for_single_agent_state():
    bg = _selector()
    with pytest.raises(ValueError, match="stateful per agent"):
        bg.step(torch.ones(2, 3), ox=0.0, ado=0.0, ht=0.0)


def test_reward_requires_a_committed_action_and_reset_retains_weights():
    bg = _selector()
    weights = bg.w_go.clone()
    with pytest.raises(RuntimeError, match="committed action"):
        bg.reward(1.0, torch.ones(3), da=1.0, ado=0.0)

    bg.step(torch.ones(3), ox=0.0, ado=0.0, ht=0.0)
    bg.reset_state()
    torch.testing.assert_close(bg.w_go, weights)
    torch.testing.assert_close(bg.acc, torch.zeros_like(bg.acc))
    assert bg._last_action is None


def test_default_sigma_thresholds_are_reachable_and_fire():
    cfg = PathologyCfg()
    assert cfg.sigma_epilepsy < 1.0632
    assert cfg.sigma_coma > 0.905

    epilepsy_state = _new_pathology_state()
    for _ in range(10):
        epilepsy = _advance_pathology_state(
            epilepsy_state, cfg, spike_count=3, neuron_count=100,
            local_sigma=1.06, low_energy_fraction=0.0,
            excitatory_drive=1.0, inhibitory_drive=1.0, dt_ms=10.0)
    assert "criticality_epilepsy" in epilepsy["active_flags"]

    coma_state = _new_pathology_state()
    for _ in range(50):
        coma = _advance_pathology_state(
            coma_state, cfg, spike_count=3, neuron_count=100,
            local_sigma=0.90, low_energy_fraction=0.0,
            excitatory_drive=1.0, inhibitory_drive=1.0, dt_ms=10.0)
    assert "criticality_coma" in coma["active_flags"]


@pytest.mark.skipif(
    os.environ.get("ZIWAGO_SKIP_CUDA_SMOKE") == "1" or not torch.cuda.is_available(),
    reason="CUDA smoke test disabled or CUDA is unavailable",
)
def test_cuda_context_keeps_weights_noise_action_and_value_on_device():
    bg = _selector()
    ctx = torch.tensor([1.0, 0.0, 0.0], device="cuda")
    out = bg.step(ctx, ox=0.0, ado=0.0, ht=0.0)

    assert out.action.device.type == "cuda"
    assert out.value.device.type == "cuda"
    assert bg.w_go.device.type == "cuda"
    assert bg.acc.device.type == "cuda"
