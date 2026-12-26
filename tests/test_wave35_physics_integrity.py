"""Wave35 direct physical-owner regression witnesses."""
import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg
from ziwago.core.neuron import USNeuronPool, mg_block
from ziwago.core.synapse import GenesisSynapse
from test_wave30_physics_contracts import digest


@pytest.mark.parametrize('which', ['own', 'cross', 'edge_row'])
def test_clock_latches_1d_events_before_resource_and_trace_writes(which):
    def make():
        syn = GenesisSynapse(2, 2, USSynapseCfg(density=1.), seed=31)
        syn.z_pre.fill_(.25)
        syn.z_post.fill_(.5)
        syn.tag.fill_(.35)
        syn.u_syn.fill_(.8)
        syn.enable_het_syn = True
        return syn
    a, b = make(), make()
    def events(syn):
        if which == 'own':
            return syn.z_pre, syn.z_post
        if which == 'cross':
            return syn.z_post, syn.z_pre
        return syn.tag[0], syn.u_syn[0]
    x, y = events(a)
    cx, cy = events(b)
    a.advance_time(16., s_pre=x, s_post=y, spend_resource=True)
    b.advance_time(16., s_pre=cx.clone(), s_post=cy.clone(), spend_resource=True)
    assert digest(a) == digest(b)


@pytest.mark.parametrize('bad', ['dt', 'shape', 'nan'])
def test_het_syn_rejects_bad_event_before_lazy_allocation(bad):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.))
    dt, x = 1., torch.ones(3)
    if bad == 'dt':
        dt = -1.
    elif bad == 'shape':
        x = torch.ones(4)
    else:
        x[0] = float('nan')
    before = digest(syn)
    with pytest.raises(ValueError):
        syn.step_het_syn_traces(x, dt=dt)
    assert digest(syn) == before
    assert not hasattr(syn, 'het_trace')


def test_het_syn_lazy_state_matches_migrated_owner_dtype():
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.), seed=31)
    expected = GenesisSynapse(3, 2, USSynapseCfg(density=1.), seed=31)
    expected._ensure_het_syn_state()
    # Exercise a dtype migration on CPU; source logic uses the same device
    # selection for CUDA, but Wave35 does not execute GPU.
    for name, value in list(vars(syn).items()):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            setattr(syn, name, value.double())
    syn.step_het_syn_traces(torch.zeros(3, dtype=torch.float64), dt=1.)
    assert syn.het_trace.dtype == syn.tau_syn_het.dtype == syn.w_slow.dtype
    assert torch.equal(syn.tau_syn_het, expected.tau_syn_het.double())


def test_het_syn_bad_restored_dtype_before_elapsed_write():
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.))
    syn._ensure_het_syn_state()
    syn.tau_syn_het = syn.tau_syn_het.double()
    before = digest(syn)
    with pytest.raises(ValueError, match='dtype'):
        syn.step_het_syn_traces(torch.ones(3), dt=1.)
    assert digest(syn) == before


@pytest.mark.parametrize('bad', ['error_level', 'bdnf', 'w_min'])
def test_structural_plasticity_rejects_before_deleting_existing_edge(bad):
    syn = GenesisSynapse(2, 2, USSynapseCfg(density=1.))
    syn.w_slow.zero_()
    syn.spine_age.fill_(100.)
    syn.spine_health.zero_()
    controls = dict(max_frac=.5, error_level=.2, bdnf=.4)
    if bad == 'w_min':
        syn.cfg.w_min = float('nan')
    else:
        controls[bad] = float('nan')
    before = digest(syn)
    with pytest.raises(ValueError):
        syn.structural_plasticity(**controls)
    assert digest(syn) == before


def test_magnesium_free_block_is_finite_unity_even_at_extreme_voltage():
    v = torch.tensor([-1.e6, -70., 0., 1.e6])
    assert torch.equal(mg_block(v, 0.), torch.ones_like(v))


@pytest.mark.parametrize('name,value', [('mg', -1.), ('g_a', float('nan')), ('g_d', -.25),
                                        ('g_l', -1.), ('zero_basal', 0.)])
def test_bad_neuron_conductance_cfg_before_mutation(name,value):
    cfg = USNeuronCfg(stochastic=False)
    n = USNeuronPool(2,cfg)
    n.reset_state(1)
    if name == 'zero_basal':
        cfg.g_l = cfg.g_d = 0.
    else:
        setattr(cfg,name,value)
    before = digest(n)
    with pytest.raises(ValueError):
        n.step(torch.ones(1,2),torch.ones(1,2),torch.zeros(1,2))
    assert digest(n) == before


def test_legacy_learning_latches_1d_trace_events_before_local_mutation():
    def make():
        syn = GenesisSynapse(2, 2, USSynapseCfg(density=1.), seed=31)
        syn.z_pre.fill_(.25)
        syn.z_post.fill_(.5)
        syn.tag.fill_(.35)
        syn.enable_het_syn = True
        return syn
    a,b = make(),make()
    a.learn(a.tag[0], a.z_pre, a.z_post, f_mod=.6, dt=16.)
    b.learn(b.tag[0].clone(), b.z_pre.clone(), b.z_post.clone(), f_mod=.6, dt=16.)
    assert digest(a) == digest(b)
