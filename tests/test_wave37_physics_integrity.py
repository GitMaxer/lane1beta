"""Wave37 clock ownership and legacy resource ordering regressions."""
import math
import pytest
import torch

from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from test_wave30_physics_contracts import digest


def _syn():
    s=GenesisSynapse(2,2,USSynapseCfg(density=1.,eta=0.),seed=31)
    s.u_syn.fill_(.55)
    s.spine_health.fill_(.4)
    s.eligibility.fill_(.25)
    s.enable_het_syn=True
    return s


def test_identical_legacy_physical_event_does_not_depend_on_teaching_gate():
    open_,closed,external=_syn(),_syn(),_syn()
    external.externally_clocked=True
    x=torch.tensor([[1.,.25]])
    post=torch.zeros(1,2)
    for _ in range(3):
        open_.learn(post,x,post,f_mod=1.,dt=32.)
        closed.learn(post,x,post,f_mod=0.,dt=32.)
        external.advance_time(32.,x,post,spend_resource=True)
    for name in ('u_syn','spine_health','spine_age','eligibility','tag','z_pre','z_post',
                 'pre_silence_ticks','het_trace','tau_syn_het','pre_isi_ema'):
        assert torch.equal(getattr(open_,name),getattr(closed,name)),name
        # Legacy has a documented spend-before-recovery ordering; native
        # externally clocked mode has recovery-before-spend. The gate cannot
        # change order within either owner.
        if name != "u_syn":
            assert torch.equal(getattr(open_,name),getattr(external,name)),name


@pytest.mark.parametrize('which',['active','closed','quiet'])
def test_legacy_recovery_matches_clock_even_for_negative_glutamine_or_tiny_event(which):
    a,b=_syn(),_syn()
    a.glutamine_rate=b.glutamine_rate=-1.
    x=torch.full((1,2),1e-7 if which=='quiet' else .5)
    z=torch.zeros(1,2)
    a.learn(z,x,z,f_mod=0. if which=='closed' else .3,dt=64.)
    b.advance_time(64.,x,z,spend_resource=True)
    assert torch.equal(a.u_syn,b.u_syn)


@pytest.mark.parametrize('mode',['clock','split_idle','legacy_open','legacy_closed'])
def test_unrepresentable_elapsed_age_is_rejected_before_first_write(mode):
    s=_syn()
    s.tag.fill_(.5)
    if mode=='split_idle':
        s.u_syn.fill_(0.)
    before=digest(s)
    z=torch.zeros(1,2)
    with pytest.raises(ValueError,match='spine age'):
        if mode=='clock':
            s.advance_time(1e300,z,z)
        elif mode=='split_idle':
            s.advance_idle(1e300,per_tick_ms=32.)
        else:
            s.learn(z,torch.ones(1,2),z,f_mod=1. if mode=='legacy_open' else 0.,dt=1e300)
    assert digest(s)==before


@pytest.mark.parametrize('bad',['negative_tau','nan_tau','overflowed_age','bad_isi'])
def test_het_syn_rejects_bad_restored_physics_before_elapsed_mutation(bad):
    s=_syn()
    s._ensure_het_syn_state()
    if bad=='negative_tau':
        s.tau_syn_het[0,0]=-1.
    elif bad=='nan_tau':
        s.tau_syn_het[0,0]=float('nan')
    elif bad=='overflowed_age':
        s.pre_silence_ticks.fill_(torch.finfo(torch.float32).max)
    else:
        s.pre_isi_ema[0]=float('nan')
    before=digest(s)
    with pytest.raises(ValueError):
        s.step_het_syn_traces(torch.ones(2),dt=1e38 if bad=='overflowed_age' else 1.,adapt_tau=False)
    assert digest(s)==before


def test_inference_het_syn_decay_uses_no_unavailable_version_counter():
    s=_syn()
    with torch.inference_mode():
        s._ensure_het_syn_state()
        out=s.step_het_syn_traces(torch.ones(2),dt=1.)
    assert torch.isfinite(out).all()
