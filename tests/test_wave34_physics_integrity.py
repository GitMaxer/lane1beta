"""Wave34 state-admission and causal credit regressions on native CPU owners."""
import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from test_wave30_physics_contracts import digest


@pytest.mark.parametrize('idle', [False, True])
def test_no_physical_dendrite_frame_means_no_basal_learning(idle):
    tree = DendriticTree(2, 3, n_branch=3, seed=3)
    x = torch.ones(1, 3)
    if idle:
        tree.step(x, torch.zeros(1, 2))
        tree.advance_idle(5.)
    before = digest(tree)
    assert tree.learn(torch.ones(1, 2), x_in=x) == 0.
    assert digest(tree) == before


def test_dendrite_credit_latches_available_event_not_future_caller_mutation():
    tree = DendriticTree(2, 3, n_branch=3)
    spike = torch.ones(1, 2)
    tree.step(torch.ones(1, 3), spike)
    before = tree.somatic_error().clone()
    spike.zero_()
    assert torch.equal(tree.somatic_error(), before)


@pytest.mark.parametrize('x,apical', [(torch.ones(2, 4), None),
                                       (torch.ones(2, 3), torch.ones(2, 4)),
                                       (torch.ones(1, 3), torch.ones(2, 2))])
def test_dendrite_wrong_shape_before_reset_or_branch_write(x, apical):
    tree = DendriticTree(2, 3, n_branch=3)
    before = digest(tree)
    with pytest.raises(ValueError):
        tree.step(x, torch.zeros(x.shape[0], 2), apical_potential=apical)
    assert digest(tree) == before


@pytest.mark.parametrize('name,value', [
    ('g_nmda', torch.ones(2, 3)), ('g_gaba', torch.ones(1, 3)),
    ('g_gaba_d', torch.ones(2, 2)), ('i_ext', torch.ones(2, 1, 2)),
    ('ephaptic_mv', torch.ones(2, 2)), ('ach', -.5),
    ('histamine', -.4), ('nmda_gain', float('nan')),
])
def test_neuron_bad_auxiliary_admission_before_first_physical_write(name, value):
    neuron = USNeuronPool(2, USNeuronCfg(stochastic=False))
    neuron.reset_state(1)
    args = dict(g_ampa=torch.ones(1, 2), g_nmda=torch.zeros(1, 2), g_gaba=torch.zeros(1, 2))
    args[name] = value
    before = digest(neuron)
    with pytest.raises(ValueError, match=name):
        neuron.step(**args)
    assert digest(neuron) == before


@pytest.mark.parametrize('name,value', [('tau_x', 0.), ('decay', -1.), ('glutamine_rate', float('nan'))])
def test_synapse_bad_clock_parameter_no_partial_physiology(name, value):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.))
    syn.tag.fill_(1.)
    syn.eligibility.fill_(1.)
    setattr(syn if name == 'glutamine_rate' else syn.cfg, name, value)
    before = digest(syn)
    with pytest.raises(ValueError, match=name):
        syn.advance_time(.5, torch.ones(1, 3), torch.ones(1, 2))
    assert digest(syn) == before


@pytest.mark.parametrize('bad', ['error', 'ltp_field', 'transmission_gate', 'decay'])
def test_synaptic_learning_invalid_admission_no_telemetry_or_age_writes(bad):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.))
    syn.tag.fill_(1.)
    params = dict(error=torch.ones(1, 2), s_pre=torch.ones(1, 3),
                  s_post=torch.ones(1, 2), f_mod=1., ca_plateau_fraction=.2)
    if bad == 'error':
        params[bad] = torch.ones(1, 3)
    elif bad == 'ltp_field':
        params[bad] = torch.ones(4)
        params['ltp_field_axis'] = 'pre'
    elif bad == 'transmission_gate':
        params[bad] = (torch.ones(2, 3), torch.ones(1, 2))
    else:
        syn.cfg.decay = float('nan')
    before = digest(syn)
    with pytest.raises(ValueError):
        syn.learn(**params)
    assert digest(syn) == before
