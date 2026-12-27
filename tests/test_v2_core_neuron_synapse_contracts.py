from __future__ import annotations

import math

import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse, SCAFFOLD_HARD, SCAFFOLD_PLASTIC


def _synapse(n_pre: int = 2, n_post: int = 2, sign: str = "exc") -> GenesisSynapse:
    return GenesisSynapse(
        n_pre=n_pre,
        n_post=n_post,
        cfg=USSynapseCfg(density=1.0, sign=sign),
        seed=17,
    )


def test_read_only_policy_blocks_all_direct_weight_and_topology_updates():
    syn = _synapse()
    syn.w_slow.fill_(0.2)
    syn.w_fast.fill_(0.1)
    syn.tag.fill_(1.0)
    syn.learning_enabled = False
    before_slow = syn.w_slow.clone()
    before_fast = syn.w_fast.clone()
    before_mask = syn.mask.clone()

    syn.learn(torch.ones(1, 2), torch.ones(1, 2), torch.ones(1, 2), f_mod=1.0)
    assert syn.homeostatic_scale()["status"] == "blocked_learning_disabled"
    assert syn.consolidate_tagged(torch.ones(2)) == 0
    assert syn.consolidate(return_stats=True)["status"] == "blocked_learning_disabled"
    assert syn.structural_plasticity(max_frac=1.0) == (0, 0)
    assert syn.sprout_from_coactivity(torch.ones(2), torch.ones(2)) == 0
    with pytest.raises(RuntimeError, match="read-only"):
        syn.w = torch.zeros_like(syn.w_slow)

    torch.testing.assert_close(syn.w_slow, before_slow)
    torch.testing.assert_close(syn.w_fast, before_fast)
    assert torch.equal(syn.mask, before_mask)


def test_hard_edges_are_immutable_to_homeostasis_consolidation_and_istdp():
    syn = _synapse(sign="inh")
    syn.enable_scaffold = True
    syn.scaffold_state.fill_(SCAFFOLD_HARD)
    syn.w_slow.fill_(-0.2)
    syn.w_fast.fill_(-0.1)
    syn.tag.fill_(1.0)
    syn.target_row_norm.fill_(0.8)
    before_slow = syn.w_slow.clone()
    before_fast = syn.w_fast.clone()

    syn.homeostatic_scale(sigma_factor=1.2)
    syn.consolidate(factor=0.8)
    syn.consolidate_tagged(torch.ones(syn.n_pre), factor=0.8)
    syn.istdp_vogels(torch.ones(1, syn.n_pre), torch.ones(1, syn.n_post))

    torch.testing.assert_close(syn.w_slow, before_slow)
    torch.testing.assert_close(syn.w_fast, before_fast)


def test_consolidation_transfers_only_the_amount_removed_from_fast_weight():
    syn = _synapse()
    syn.w_slow.fill_(0.1)
    syn.w_fast.fill_(0.2)
    syn.tag.fill_(1.0)
    before_total = syn.w_slow + syn.w_fast

    report = syn.consolidate(factor=0.5, return_stats=True)

    torch.testing.assert_close(syn.w_slow + syn.w_fast, before_total - 0.0005)
    assert report["requested_transfer_l1"] == pytest.approx(0.16 * syn.n_pre * syn.n_post)
    assert report["applied_transfer_l1"] == pytest.approx(0.16 * syn.n_pre * syn.n_post)


def test_batch_learning_uses_within_example_coincidences():
    syn = _synapse(n_pre=1, n_post=1)
    syn.w_slow.zero_()
    syn.externally_clocked = True
    error = torch.tensor([[0.0], [1.0]])
    pre = torch.tensor([[1.0], [0.0]])
    post = torch.zeros_like(error)

    syn.learn(error, pre, post, f_mod=1.0)

    assert syn.eligibility.item() == pytest.approx(0.0)
    assert syn.w_slow.item() == pytest.approx(0.0)
    assert syn.w_fast.item() == pytest.approx(0.0)


def test_pruned_and_reborn_edge_has_no_inherited_edge_local_state():
    syn = _synapse(n_pre=2, n_post=2)
    syn.enable_het_syn = True
    syn._ensure_het_syn_state()
    syn.w_slow.fill_(0.5)
    syn.w_fast.fill_(0.0)
    syn.w_slow[0, 0] = 0.0
    syn.tag[0, 0] = 0.0
    syn.eligibility[0, 0] = 0.7
    syn.spine_age[0, 0] = 21.0
    syn.spine_health[0, 0] = 0.1
    syn.het_trace[0, 0] = 0.9
    syn.tau_syn_het[0, 0] = 1234.0
    syn.pnn_maturity[0, 0] = 0.8
    syn.replay_captures[0, 0] = 3
    syn.sleep_cycles_survived[0, 0] = 4
    syn.si_omega[0, 0] = 0.6
    syn.si_importance[0, 0] = 0.7
    syn.si_w_anchor[0, 0] = 0.8

    pruned, sprouted = syn.structural_plasticity(
        prune_thresh=0.1, max_frac=0.25, error_level=0.0, bdnf=0.35)

    assert (pruned, sprouted) == (1, 1)
    assert syn.mask[0, 0]
    assert syn.w_slow[0, 0] == pytest.approx(0.05)
    assert syn.w_fast[0, 0] == 0.0
    assert syn.u_syn[0, 0] == 1.0
    for field in ("tag", "eligibility", "spine_age", "pnn_maturity",
                  "het_trace", "si_omega", "si_importance"):
        assert getattr(syn, field)[0, 0] == 0.0, field
    assert syn.si_w_anchor[0, 0] == pytest.approx(0.05)
    assert syn.spine_health[0, 0] == pytest.approx(0.5)
    assert syn.tau_syn_het[0, 0] == pytest.approx(max(2.0, syn.cfg.tau_x))
    assert syn.scaffold_state[0, 0] == SCAFFOLD_PLASTIC
    assert syn.replay_captures[0, 0] == 0
    assert syn.sleep_cycles_survived[0, 0] == 0


def test_calcium_uses_stable_exponential_decay_for_large_dt():
    cfg = USNeuronCfg(dt=25.0, tau_ca=20.0, stochastic=False)
    neuron = USNeuronPool(2, cfg)
    neuron.reset_state(1)
    neuron.ca.fill_(2.0)
    zero = torch.zeros(1, 2)

    neuron.step(zero, zero, zero)

    expected = 2.0 * math.exp(-25.0 / 20.0)
    torch.testing.assert_close(neuron.ca, torch.full_like(neuron.ca, expected))
    assert bool((neuron.ca >= 0.0).all())


def test_ou_noise_decay_is_stable_when_dt_exceeds_tau():
    cfg = USNeuronCfg(dt=20.0, tau_ou=10.0, sigma=0.0, stochastic=True)
    neuron = USNeuronPool(2, cfg)
    neuron.reset_state(1)
    neuron.noise.fill_(1.0)
    zero = torch.zeros(1, 2)

    neuron.step(zero, zero, zero)

    torch.testing.assert_close(
        neuron.noise, torch.full_like(neuron.noise, math.exp(-2.0)))


@pytest.mark.parametrize("input_name", [
    "g_nmda", "g_gaba", "g_gaba_d", "i_ext", "ephaptic_mv",
])
def test_neuron_rejects_broadcastable_wrong_input_shapes_before_state_mutation(input_name):
    neuron = USNeuronPool(2, USNeuronCfg(stochastic=False))
    neuron.reset_state(1)
    zero = torch.zeros(1, 2)
    kwargs = {"g_nmda": zero, "g_gaba": zero, input_name: torch.ones(1, 1)}
    before = {
        name: value.clone()
        for name, value in vars(neuron).items()
        if isinstance(value, torch.Tensor)
    }

    with pytest.raises(ValueError, match=input_name):
        neuron.step(zero, **kwargs)

    for name, value in before.items():
        assert torch.equal(getattr(neuron, name), value), name


def test_invalid_target_spike_rate_rejects_before_neuron_state_mutation():
    cfg = USNeuronCfg(stochastic=False, target_spike_rate=0.0)
    neuron = USNeuronPool(2, cfg)
    neuron.reset_state(1)
    zero = torch.zeros(1, 2)
    before = {
        name: value.clone()
        for name, value in vars(neuron).items()
        if isinstance(value, torch.Tensor)
    }

    with pytest.raises(ValueError, match="target_spike_rate"):
        neuron.step(zero, zero, zero)

    for name, value in before.items():
        assert torch.equal(getattr(neuron, name), value), name


@pytest.mark.parametrize("input_name", ["g_ampa", "g_nmda", "g_gaba", "g_gaba_d", "i_ext", "ephaptic_mv"])
def test_neuron_rejects_nonfinite_inputs_before_state_mutation(input_name):
    neuron = USNeuronPool(2, USNeuronCfg(stochastic=False))
    neuron.reset_state(1)
    zero = torch.zeros(1, 2)
    kwargs = {"g_nmda": zero, "g_gaba": zero}
    kwargs[input_name] = torch.full((1, 2), float("nan"))
    if input_name == "g_ampa":
        args = (kwargs[input_name], zero, zero)
    else:
        args = (zero, kwargs.pop("g_nmda"), kwargs.pop("g_gaba"))
        kwargs["g_nmda"] = zero
        kwargs["g_gaba"] = zero
    before = {
        name: value.clone()
        for name, value in vars(neuron).items()
        if isinstance(value, torch.Tensor)
    }
    with pytest.raises(ValueError, match=input_name):
        neuron.step(*args, **kwargs)
    for name, value in before.items():
        assert torch.equal(getattr(neuron, name), value), name


def test_local_prediction_uses_threshold_and_gain_from_spike_tick():
    cfg = USNeuronCfg(stochastic=False)
    neuron = USNeuronPool(2, cfg)
    neuron.reset_state(1)
    gain_before = neuron.ip_gain.clone()
    g_ampa = torch.full((1, 2), 0.5)
    zero = torch.zeros(1, 2)

    output = neuron.step(g_ampa, zero, zero, ach=0.3, ne=0.2)

    expected = cfg.phi_max * torch.sigmoid(
        cfg.beta * (neuron.v_star_d() - output.theta_eff)
        * (1.0 + 0.6 * 0.2) * gain_before)
    torch.testing.assert_close(output.rate_d, expected)
