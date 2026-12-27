"""Physical owners must reject invalid inputs before persistent state advances."""

import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from test_wave30_physics_contracts import digest


def _pool(**kwargs):
    p = USNeuronPool(3, USNeuronCfg(**kwargs))
    p.reset_state(2)
    p._noise_seed = 19
    return p


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('field', ['g_ampa','g_nmda','g_gaba','g_gaba_d','i_ext','ephaptic_mv'])
def test_invalid_neuron_event_cannot_change_membrane_rng_or_trace(field,bad):
    p = _pool(stochastic=True)
    events = {name: torch.zeros(2,3) for name in ('g_ampa','g_nmda','g_gaba')}
    events[field]=torch.zeros(2,3); events[field][0,0]=bad
    before=digest(p); rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match=field):
        p.step(**events)
    assert digest(p)==before
    assert torch.equal(torch.get_rng_state(),rng)


def test_real_broadcast_currents_and_conductances_preserve_native_arithmetic():
    a,b=_pool(stochastic=False),_pool(stochastic=False)
    ff=torch.full((2,3),.2); fb=torch.tensor([[.1,.2,.3]]); inh=torch.tensor(.02)
    a.step(ff,fb,inh,i_ext=.5,g_gaba_d=inh,ephaptic_mv=.1)
    b.step(ff,fb.expand_as(ff),inh.expand_as(ff),i_ext=torch.full_like(ff,.5),
           g_gaba_d=inh.expand_as(ff),ephaptic_mv=torch.full_like(ff,.1))
    assert digest(a)==digest(b)


@pytest.mark.parametrize('field',['e_exc','e_cl','e_k','e_l','beta_adapt','sigma','theta','k_atp'])
def test_changed_nonfinite_physical_parameter_cannot_poison_state(field):
    p=_pool(stochastic=True);setattr(p.cfg,field,float('nan'))
    before=digest(p)
    z=torch.zeros(2,3)
    with pytest.raises(ValueError,match=field):
        p.step(z,z,z)
    assert digest(p)==before


@pytest.mark.parametrize('which',['basal','apical'])
def test_clipped_dendrite_rejects_linear_receipt_before_first_physical_write(which):
    p=_pool(stochastic=True,e_exc=100.); before=digest(p)
    z=torch.zeros(2,3); dense=torch.full_like(z,1e4)
    receipt={'preserve':1}
    with pytest.raises(ValueError,match='Clipped'):
        p.step(dense if which=='basal' else z,dense if which=='apical' else z,z,
               integration_factors=receipt)
    assert digest(p)==before
    assert receipt=={'preserve':1}


def _synapse(external=False):
    s=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=31)
    s.externally_clocked=external
    s.z_pre.fill_(.25);s.z_post.fill_(.1);s.eligibility.fill_(.2)
    return s


@pytest.mark.parametrize('field',['error','s_pre','s_post'])
@pytest.mark.parametrize('external,gate', [(False,1.),(False,0.),(True,1.),(True,0.)])
def test_nonfinite_credit_event_rejected_before_weights_or_eligibility(field,external,gate):
    s=_synapse(external)
    events={'error':torch.ones(2,2),'s_pre':torch.ones(2,3),'s_post':torch.ones(2,2)}
    events[field][0,0]=float('nan')
    before=digest(s)
    with pytest.raises(ValueError,match=field):
        s.learn(**events,f_mod=gate)
    assert digest(s)==before


@pytest.mark.parametrize('which',['pre','post','NO'])
@pytest.mark.parametrize('kind',['nan','cast_overflow','complex'])
def test_bad_credit_field_rejected_before_state_mutation(which,kind):
    s=_synapse(True)
    err,x,post=torch.ones(2,2),torch.ones(2,3),torch.ones(2,2)
    opts={}
    field=torch.ones(3 if which=='pre' else 2)
    if kind=='nan':field[0]=float('nan')
    elif kind=='cast_overflow':field=field.double();field[0]=1e300
    else:field=field.to(torch.complex64);field[0]=1j
    if which=='NO':opts.update(ltp_field=field,ltp_field_axis='post')
    else:opts['transmission_gate']=(field,torch.ones_like(post)) if which=='pre' else (torch.ones_like(x),field)
    before=digest(s)
    with pytest.raises(ValueError,match='finite|dense real'):
        s.learn(err,x,post,f_mod=1.,**opts)
    assert digest(s)==before


@pytest.mark.parametrize('field',['s_pre','s_post'])
@pytest.mark.parametrize('kind',['nan','cast_overflow','complex'])
def test_clock_event_preflight_does_not_consume_elapsed_time(field,kind):
    s=_synapse(True); x=torch.ones(2,3);post=torch.ones(2,2)
    bad=x.clone() if field=='s_pre' else post.clone()
    if kind=='nan':bad[0,0]=float('nan')
    elif kind=='cast_overflow':bad=bad.double();bad[0,0]=1e300
    else:bad=bad.to(torch.complex64);bad[0,0]=1j
    kw={'s_pre':x,'s_post':post};kw[field]=bad
    before=digest(s)
    with pytest.raises(ValueError,match=field):
        s.advance_time(3.,**kw,pre_active=True)
    assert digest(s)==before


@pytest.mark.parametrize('which',['clock','legacy_open','legacy_closed','legacy_quiet'])
@pytest.mark.parametrize('bad',['tau_nan','tau_negative','isi_nan'])
def test_hetsyn_owner_checks_nested_state_before_earlier_clock_or_credit_writes(which,bad):
    s=_synapse();s.enable_het_syn=True;s._ensure_het_syn_state()
    if bad=='tau_nan':s.tau_syn_het[0,0]=float('nan')
    elif bad=='tau_negative':s.tau_syn_het[0,0]=-1.
    else:s.pre_isi_ema[0]=float('nan')
    before=digest(s);x=torch.ones(1,3);z=torch.ones(1,2)
    with pytest.raises(ValueError,match='HetSyn'):
        if which=='clock':s.advance_time(1.,x,z)
        elif which=='legacy_quiet':
            s.z_pre.zero_();before=digest(s)
            s.learn(z*0,x*0,z,f_mod=1.)
        else:s.learn(z,x,z,f_mod=1. if which=='legacy_open' else 0.)
    assert digest(s)==before


@pytest.mark.parametrize('which',['clock','legacy'])
def test_tiny_held_glutamine_recovery_resolves_fp64_increment(which):
    import math
    s=_synapse();s.u_syn=s.u_syn.double().fill_(.1);s.glutamine_rate=1e-14
    old=s.u_syn.clone();x=torch.zeros(1,3);z=torch.zeros(1,2)
    if which=='clock':s.advance_time(1.,x,z,decay_weights=False,spend_resource=False)
    else:s.learn(z,x,z,f_mod=0.)
    expected=.1+.9*(-math.expm1(-1e-14/500.))
    assert expected>.1
    assert torch.equal(s.u_syn,torch.full_like(old,expected))
