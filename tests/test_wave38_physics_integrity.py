"""Wave38 native PV correlation and physical teaching-scale admission."""
import pytest
import torch

from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from test_v22_column_logic_regressions import _column
from test_wave30_physics_contracts import digest


def _pv_column(spikes):
    c=_column(batch=spikes.shape[0])
    c._last_s=spikes.clone()
    c.w_pv.zero_()
    c.w_pv[0,0]=1.
    c.w_pv_in.fill_(.5)
    # Native clock ownership: use real physical column.step, no mocks.
    c._mod_ctx.update(clock_tick=1,learning_enabled=True,a1_gain=1.)
    c.pyr.external_energy=True
    for syn in (c.w_ff,c.w_fb,c.w_rec):
        syn.externally_clocked=True
    return c


def _pv_step(col, batch):
    col.step(torch.zeros(batch,4),torch.zeros(batch,8),
             f_mod=1.,vip_mod=0.,learn=True)


def test_native_batched_pv_pairs_only_within_example_events():
    s=torch.zeros(2,8)
    s[0,0]=1.
    s[1,1]=1.
    c=_pv_column(s)
    rho=min(.05,max(.01,float(c.pyr.cfg.target_spike_rate)))
    pre=(s @ c.w_pv).clamp(0.,2.)
    expected=(c.w_pv_in+(.0015*((pre.T @ (s-rho))/2.))).clamp(.05,3.)
    before=c.w_pv_in.clone()
    _pv_step(c,2)
    assert torch.equal(c.w_pv_in,expected)
    assert c.w_pv_in[0,1] < before[0,1]
    # Opposite-example firing alone cannot produce positive correlation.
    assert c.w_pv_in[0,0] > before[0,0]


def test_native_single_pv_retains_original_exact_arithmetic():
    s=torch.zeros(1,8)
    s[0,0]=1.
    c=_pv_column(s)
    rho=min(.05,max(.01,float(c.pyr.cfg.target_spike_rate)))
    before=c.w_pv_in.clone()
    expected=(before+(.0015*torch.outer((s@c.w_pv)[0].clamp(0.,2.),s[0]-rho))).clamp(.05,3.)
    _pv_step(c,1)
    assert torch.equal(c.w_pv_in,expected)


@pytest.mark.parametrize('param,value',[('phi_max',1e-300),('phi_max',1e300),
                                       ('beta',float('nan')),('refractory',float('nan'))])
def test_bad_physical_teaching_scale_rejected_before_neuron_writes(param,value):
    cfg=USNeuronCfg(stochastic=False)
    n=USNeuronPool(2,cfg)
    n.reset_state(1)
    n.v_s.fill_(-60.)
    setattr(cfg,param,value)
    before=digest(n)
    with pytest.raises(ValueError,match=param):
        n.step(torch.ones(1,2),torch.ones(1,2),torch.zeros(1,2))
    assert digest(n)==before


@pytest.mark.parametrize('param',['f_mod','vip_mod'])
def test_finite_oversized_column_gain_cannot_reach_earlier_physical_updates(param):
    s=torch.zeros(1,8)
    s[0,0]=1.
    c=_pv_column(s)
    opts=dict(f_mod=1.,vip_mod=0.,learn=True)
    opts[param]=1e300
    before=digest(c)
    with pytest.raises(ValueError,match=param):
        c.step(torch.zeros(1,4),torch.zeros(1,8),**opts)
    assert digest(c)==before
