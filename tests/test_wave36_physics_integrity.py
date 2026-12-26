"""Wave36 mixed-precision and controller write-admission regressions."""
import pytest
import torch

from ziwago.config import HomeostasisCfg, USNeuronCfg, USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.homeostasis.controller import HomeostaticController
from test_homeostasis_review_regressions import _column
from test_wave30_physics_contracts import digest


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_native_learning_widens_half_events_before_reduction(dtype):
    a=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=19)
    b=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=19)
    a.externally_clocked=b.externally_clocked=True
    error=torch.tensor([[.3,-.25],[.05,.4]],dtype=dtype)
    pre=torch.tensor([[.25,.04,.45],[.8,.002,.25]])
    post=torch.tensor([[.2,.3],[.4,.15]],dtype=dtype)
    a.learn(error,pre,post,f_mod=.4,da_phasic=.3)
    b.learn(error.float(),pre,post.float(),f_mod=.4,da_phasic=.3)
    assert digest(a)==digest(b)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_native_credit_master_fp32_inside_external_autocast(dtype):
    a=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=19)
    b=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=19)
    error=torch.tensor([[.3,-.25],[.05,.4]])
    pre=torch.tensor([[.25,.04,.45],[.8,.002,.25]])
    post=torch.tensor([[.2,.3],[.4,.15]])
    for _ in range(3):
        with torch.autocast('cpu',dtype=dtype):
            a.learn(error,pre,post,f_mod=.4,ca_plateau_fraction=.2)
        b.learn(error,pre,post,f_mod=.4,ca_plateau_fraction=.2)
    assert digest(a)==digest(b)


@pytest.mark.parametrize('name', ['f_mod','ach','eta'])
def test_finite_but_unrepresentable_learning_gain_precedes_writes(name):
    s=GenesisSynapse(3,2,USSynapseCfg(density=1.))
    params=dict(error=torch.ones(1,2),s_pre=torch.ones(1,3),
                s_post=torch.zeros(1,2),f_mod=.4)
    if name=='eta':
        s.cfg.eta=1e300
    else:
        params[name]=1e300
    before=digest(s)
    with pytest.raises(ValueError,match='gain'):
        s.learn(**params)
    assert digest(s)==before


@pytest.mark.parametrize('zero', ['rate', 'max_step_fraction'])
def test_zero_homeostatic_actuator_budget_never_writes_or_nan(zero):
    s=GenesisSynapse(3,2,USSynapseCfg(density=1.))
    # No-op actuator budget must not become an undocumented repair/clamp.
    s.w_slow[0,0]=3.
    before=digest(s)
    r=s.homeostatic_scale(sigma_factor=1e300,**{zero:0.})
    assert r['rows_scaled']==0 and r['applied_factor_mean']==1.
    assert digest(s)==before


@pytest.mark.parametrize('kind',['bad_target','overflowed_norm'])
def test_only_eligible_homeostatic_rows_can_be_changed(kind):
    s=GenesisSynapse(3,2,USSynapseCfg(density=1.))
    s.w_slow[0].fill_(3.)
    if kind=='bad_target':
        s.target_row_norm[0]=float('nan')
    else:
        s.w_slow[0].fill_(torch.finfo(torch.float32).max)
    before=s.w_slow[0].clone()
    r=s.homeostatic_scale(sigma_factor=1.05,rate=1.)
    assert r['rows_eligible']==1
    assert torch.equal(s.w_slow[0],before)


def test_idle_elapsed_tick_arithmetic_rejects_before_mutation():
    n=USNeuronPool(2,USNeuronCfg(stochastic=False,dt=1e-300))
    n.reset_state(1)
    n.v_s.fill_(-60.)
    before=digest(n)
    with pytest.raises(ValueError,match='elapsed tick'):
        n.advance_idle(1e300)
    assert digest(n)==before


@pytest.mark.parametrize('kind',['rate','met_gain','target'])
def test_homeostatic_late_zone_missing_valid_measurement_rejects_before_first_write(kind):
    ctl=HomeostaticController(HomeostasisCfg(wnorm_every=0))
    a,b=_column('A'),_column('B')
    if kind=='rate':
        b.pyr.r_ip.fill_(float('nan'))
    elif kind=='met_gain':
        b.pyr.met_gain=float('nan')
    else:
        b.pyr.cfg.target_spike_rate=float('nan')
    before=(digest(ctl),digest(a),digest(b))
    with pytest.raises(ValueError):
        ctl.regulate([a,b],sigma=1.5,dt_ms=32.)
    assert (digest(ctl),digest(a),digest(b))==before


def test_fp16_autocast_batch_sum_cannot_overflow_before_average_credit():
    s=GenesisSynapse(1,1,USSynapseCfg(density=1.))
    r=GenesisSynapse(1,1,USSynapseCfg(density=1.))
    s.externally_clocked=r.externally_clocked=True
    s.z_pre.fill_(200.);r.z_pre.fill_(200.)
    v=torch.ones(1024,1)
    with torch.autocast('cpu',dtype=torch.float16):
        s.learn(v,v,v,f_mod=.4,da_phasic=.3)
    r.learn(v,v,v,f_mod=.4,da_phasic=.3)
    assert torch.isfinite(s.eligibility).all()
    assert digest(s)==digest(r)


@pytest.mark.parametrize('voltage,mg,dtype',[(-200.,.001,torch.float16),
                                             (1e6,1e300,torch.float32)])
def test_nmda_block_stable_for_extreme_finite_intermediate(voltage,mg,dtype):
    from ziwago.core.neuron import mg_block
    import math
    v=torch.tensor([voltage],dtype=dtype)
    reference=torch.sigmoid(.062*v.double()-(math.log(mg)-math.log(3.57))).to(dtype)
    block=mg_block(v,mg)
    torch.testing.assert_close(block,reference,atol=0.,rtol=0.)
