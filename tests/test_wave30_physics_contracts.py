"""CPU regressions: preserve explicit protection, clocking and finite physics."""
import math

import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg
from ziwago.core.dendrite import DendriticTree
from ziwago.core.multirate import MinicolumnStateHierarchy
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse, SCAFFOLD_PLASTIC, SCAFFOLD_SOFT, SCAFFOLD_HARD
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


def protected_synapse(scaffold):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.0, decay=.9))
    syn.enable_scaffold = scaffold
    syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    syn.pinned_block_mask = torch.zeros_like(syn.mask)
    syn.pinned_block_mask[0, 0] = True
    syn.w_slow.fill_(.3)
    syn.w_fast.fill_(.2)
    return syn


@pytest.mark.parametrize('scaffold', [False, True])
@pytest.mark.parametrize('operation', ['clock', 'idle', 'active', 'quiet', 'consolidate'])
def test_pin_is_independent_of_scaffold_and_all_weight_decay_paths(scaffold, operation):
    syn = protected_synapse(scaffold)
    before_slow, before_fast = syn.w_slow.clone(), syn.w_fast.clone()
    if operation == 'clock':
        syn.advance_time(1.)
    elif operation == 'idle':
        syn.advance_idle(2.)
    elif operation == 'active':
        syn.learn(torch.ones(1, 2), torch.ones(1, 3), torch.ones(1, 2), 1.)
    elif operation == 'quiet':
        syn.learn(torch.zeros(1, 2), torch.zeros(1, 3), torch.zeros(1, 2), 1.)
    else:
        syn.consolidate(.25)
    assert torch.equal(syn.w_slow[0, 0], before_slow[0, 0])
    assert torch.equal(syn.w_fast[0, 0], before_fast[0, 0])
    assert not torch.equal(syn.w_slow[1, 1], before_slow[1, 1])


@pytest.mark.parametrize('operation', ['clock','active','consolidate'])
def test_connected_pin_preserves_signed_zero_bytes(operation):
    syn=protected_synapse(True)
    syn.w_slow[0,0]=-0.
    syn.w_fast[0,0]=-0.
    before_slow=syn.w_slow[0,0].view(torch.int32).clone()
    before_fast=syn.w_fast[0,0].view(torch.int32).clone()
    if operation=='clock':syn.advance_time(1.)
    elif operation=='active':syn.learn(torch.ones(1,2),torch.ones(1,3),torch.ones(1,2),1.)
    else:syn.consolidate(.25)
    assert torch.equal(syn.w_slow[0,0].view(torch.int32),before_slow)
    assert torch.equal(syn.w_fast[0,0].view(torch.int32),before_fast)


@pytest.mark.parametrize('sign,bounds', [('exc',(0.,.01)),('inh',(-.01,0.))])
@pytest.mark.parametrize('operation', ['rem','structural'])
def test_sprouting_respects_configured_weight_bounds(sign, bounds, operation):
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1., sign=sign,
                                            w_min=bounds[0], w_max=bounds[1]))
    syn.mask.zero_(); syn.w_slow.zero_()
    if operation == 'rem':
        n = syn.sprout_from_coactivity(torch.ones(3), torch.ones(2), target_density=1.)
    else:
        _, n = syn.structural_plasticity(max_frac=1., allow_pruning=False)
    assert n > 0
    assert bool(((syn.w_slow[syn.mask] >= bounds[0]) & (syn.w_slow[syn.mask] <= bounds[1])).all())
    assert torch.equal(syn.si_w_anchor[syn.mask], syn.w_slow[syn.mask])


def test_legacy_quiet_call_advances_existing_traces():
    syn = GenesisSynapse(3, 2, USSynapseCfg(density=1.))
    syn.z_post.fill_(2.)
    syn.eligibility.fill_(1.)
    syn.r_err.fill_(1.); syn.r_pre.fill_(1.)
    syn.learn(torch.zeros(1,2),torch.zeros(1,3),torch.ones(1,2),1.,dt=10.)
    torch.testing.assert_close(syn.z_post,torch.full_like(syn.z_post,2.*math.exp(-10./syn.cfg.tau_x)+1.))
    torch.testing.assert_close(syn.eligibility,torch.full_like(syn.eligibility,math.exp(-10./1000.)))
    torch.testing.assert_close(syn.r_err,torch.full_like(syn.r_err,math.exp(-10./500.)))
    torch.testing.assert_close(syn.r_pre,torch.full_like(syn.r_pre,math.exp(-10./500.)))


@pytest.mark.parametrize('name', ['f_mod','ca_plateau_fraction','ltd_shunt'])
@pytest.mark.parametrize('tensor', [False, True])
def test_nonfinite_gate_fails_before_weight_or_trace_mutation(name,tensor):
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.));syn.externally_clocked=True
    before=digest(syn)
    kw={'f_mod':1.}
    kw[name]=torch.tensor(float('nan')) if tensor else float('nan')
    with pytest.raises(ValueError,match=name):
        syn.learn(torch.ones(1,2),torch.ones(1,3),torch.ones(1,2),**kw)
    assert digest(syn)==before


def test_tensor_closed_gate_matches_scalar_closed_gate():
    a=GenesisSynapse(3,2,USSynapseCfg(density=1.)); b=GenesisSynapse(3,2,USSynapseCfg(density=1.))
    a.externally_clocked=b.externally_clocked=True
    args=(torch.ones(1,2),torch.ones(1,3),torch.ones(1,2))
    a.learn(*args, f_mod=0.);b.learn(*args, f_mod=torch.tensor(0.))
    for key in ('w_slow','w_fast','eligibility','tag','u_syn','z_pre','z_post'):
        assert torch.equal(getattr(a,key),getattr(b,key))


def test_integer_gates_and_tensor_clipping_remain_supported():
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.));syn.externally_clocked=True
    args=(torch.ones(1,2),torch.ones(1,3),torch.ones(1,2))
    syn.learn(*args, f_mod=torch.tensor(1), ca_plateau_fraction=torch.tensor(2),
              ltd_shunt=torch.tensor(-1))
    assert bool(torch.isfinite(syn.w_slow).all() and torch.isfinite(syn.w_fast).all())
    assert float(syn.last_ca_gain)==pytest.approx(1.4)
    assert float(syn.last_shunt_gain)==pytest.approx(1.)


def test_si_uses_actual_slow_motion_after_soft_cap():
    syn=GenesisSynapse(1,1,USSynapseCfg(density=1.));syn.enable_scaffold=True
    syn.scaffold_state.fill_(SCAFFOLD_SOFT);syn.w_slow.fill_(.2);syn.si_w_anchor.fill_(.2)
    syn.w_fast.fill_(.2);syn.si_omega.fill_(.01);syn.si_importance.zero_()
    syn.tag.fill_(1.)
    prior_anchor=syn.si_w_anchor.clone()
    syn.consolidate(factor=.5)
    expected=.01/((syn.w_slow-prior_anchor).square()+syn.si_xi)
    torch.testing.assert_close(syn.si_importance,expected)
    assert float((syn.w_slow-prior_anchor).abs())<=syn.v_max_soft+1e-6


def test_soft_to_hard_promotion_preserves_actual_fast_debit():
    syn=GenesisSynapse(1,1,USSynapseCfg(density=1.));syn.enable_scaffold=True
    syn.scaffold_state.fill_(SCAFFOLD_SOFT);syn.w_slow.fill_(.2);syn.si_w_anchor.fill_(.2)
    syn.w_fast.fill_(.2);syn.si_omega.fill_(.01);syn.si_importance.zero_()
    syn.tag.fill_(1.);syn.replay_captures.fill_(2);syn.pnn_maturity.fill_(.4)
    slow_before=syn.w_slow.clone();fast_before=syn.w_fast.clone()
    stats=syn.consolidate(factor=.5,replay_x=torch.ones(1),return_stats=True)
    assert int(syn.scaffold_state.item())==SCAFFOLD_HARD
    delta=syn.w_slow-slow_before
    assert float(delta)>0 and stats['transferred_synapses']==1
    torch.testing.assert_close(syn.w_fast,fast_before-delta)
    torch.testing.assert_close(syn.w_slow+syn.w_fast,slow_before+fast_before)


def test_repeated_sleep_without_conductance_has_no_previous_sleep_leak():
    h=MinicolumnStateHierarchy(4,4,cold_silence_ticks=2,warm_silence_ticks=1)
    q=dict(afferent_drive=torch.zeros(1,4),spikes=torch.zeros(1,4),v_s=torch.full((1,4),-65.),adapt=torch.zeros(1,4))
    g={f'g_{k}':torch.ones(1,4) for k in ('ampa','nmda','gaba')}
    for t in (1,2):h.update_tiers(t,**q,**g)
    h.update_tiers(3,**{**q,'afferent_drive':torch.ones(1,4)},**g)
    assert h.last_wakeup['conductances_known']
    for t in (4,5):h.update_tiers(t,**q)
    h.update_tiers(6,**{**q,'afferent_drive':torch.ones(1,4)})
    assert h.last_wakeup['conductances_known'] is False
    assert all(h.last_wakeup[f'g_{k}_sleep_used']==0. for k in ('ampa','nmda','gaba'))
    torch.testing.assert_close(h.last_wakeup['v_restored'],torch.full((4,),-70.+5.*math.exp(-1./h.tau_m)))


def test_duhamel_distinct_close_constants_do_not_use_equal_limit():
    h=MinicolumnStateHierarchy(1,tau_m=1e-6,tau_ampa=1e-5)
    v=torch.zeros(1);one=torch.ones(1);z=torch.zeros(1);dt=1e-5
    actual=h.exact_lazy_propagate(v,one,z,z,z,dt)[0]
    expected=h.e_l+(0.-h.e_l)*math.exp(-dt/h.tau_m)+h.tau_ampa/(h.tau_ampa-h.tau_m)*(math.exp(-dt/h.tau_ampa)-math.exp(-dt/h.tau_m))
    torch.testing.assert_close(actual,torch.tensor([expected]),rtol=0.,atol=1e-5)


def test_duhamel_both_exponents_underflow_safely():
    h=MinicolumnStateHierarchy(1,tau_m=1e-300,tau_ampa=math.nextafter(1e-300,math.inf),
                               tau_nmda=1e-300,tau_gaba=1e-300,tau_adapt=1e-300)
    v=torch.zeros(1);one=torch.ones(1)
    actual=h.exact_lazy_propagate(v,one,one,one,one,1e100)
    assert torch.equal(actual[0],torch.full((1,),h.e_l))
    assert all(torch.count_nonzero(x)==0 for x in actual[1:])


@pytest.mark.parametrize('dt', [-1.,float('nan'),float('inf'),0.])
def test_invalid_dendrite_time_is_rejected_without_state_change(dt):
    d=DendriticTree(2,3);d.reset_state(1);d.plateau.fill_(2.)
    before=digest(d)
    with pytest.raises(ValueError,match="dt"):
        d.step(torch.zeros(1,3),torch.zeros(1,2),dt=dt)
    assert digest(d)==before


def test_very_small_target_rate_remains_finite_in_fp32():
    n=USNeuronPool(2,USNeuronCfg(stochastic=False,target_spike_rate=1e-40));n.reset_state(1)
    z=torch.zeros(1,2)
    n.step(z,z,z)
    assert bool(torch.isfinite(n.ip_gain).all())
    assert bool(((n.ip_gain>=.5)&(n.ip_gain<=2.)).all())
    assert bool(torch.isfinite(n.theta_base).all())


@pytest.mark.parametrize('method,param', [('step','tau_adapt'),('step','theta_homeostasis_tau_ms'),('advance_idle','tau_adapt'),('advance_idle','tau_ca')])
def test_invalid_neuron_clock_parameters_fail_before_physical_writes(method,param):
    cfg=USNeuronCfg(stochastic=False);n=USNeuronPool(2,cfg);n.reset_state(1);n.v_s.fill_(-60.)
    setattr(cfg,param,0.)
    before=digest(n)
    z=torch.zeros(1,2)
    with pytest.raises(ValueError,match=param):
        n.step(z,z,z) if method=='step' else n.advance_idle(1.)
    assert digest(n)==before
