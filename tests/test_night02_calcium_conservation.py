"""Night Lab 02: conditioned calcium conservation through native comparators."""

import math

import pytest
import torch

from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from test_wave30_physics_contracts import digest
from test_scco_integration import reduced


@pytest.mark.parametrize('batch',[1,3])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('dt,tau,scale',[(1.,.2,8.),(1.,.30,8.),(10.,1.,8.)])
def test_active_refractory_silence_preserves_representable_analytic_calcium_survivor(batch,dtype,dt,tau,scale):
    p=USNeuronPool(3,USNeuronCfg(dt=dt,tau_ca=tau,stochastic=False))
    p.reset_state(batch,dtype=dtype)
    p.ca.fill_(3.);p.refr.fill_(1.0);z=torch.zeros((batch,3),dtype=dtype)
    before=digest(p)
    idle=p.project_idle_state(dt,calcium_clearance_scale=scale)['ca']
    assert digest(p)==before
    # Force raw somatic suprathreshold drive while one refractory tick blocks
    # its actual spike. This is not a fake silence or altered threshold policy.
    o=p.step(z,z,z,i_ext=120.,calcium_clearance_scale=scale,capture_refractory_dwell=True)
    assert torch.count_nonzero(o.s)==0 and bool((p.refr==0).all())
    receipt=o.refractory_dwell_summary
    assert receipt['qualifying_count']==batch*3 and receipt['emitted_supra_count']==0
    assert bool((p.ca>0).all())
    # No absolute tolerance: otherwise a false zero would pass at exp(-80).
    expected=torch.full_like(p.ca,3.*math.exp(-dt*scale/tau))
    torch.testing.assert_close(p.ca,expected,rtol=2*torch.finfo(dtype).eps,atol=0.)
    assert torch.equal(p.ca,idle)
    expected_removed=3.*math.exp(-dt/tau)*(-math.expm1(-dt*(scale-1.)/tau))
    assert p.last_scco_ca_removed==pytest.approx(expected_removed,rel=2*torch.finfo(dtype).eps)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_strong_clearance_preserves_survivor_in_promoted_calcium_owner(dtype):
    p=USNeuronPool(3,USNeuronCfg(tau_ca=.2,stochastic=False));p.reset_state(1)
    # Existing owner retains FP32 spikes; model a restored reduced-precision
    # Ca trace only, without requiring the whole pool to support half kthvalue.
    p.ca=p.ca.to(dtype).fill_(3.);p.refr.fill_(1.)
    z=torch.zeros(1,3)
    o=p.step(z,z,z,i_ext=120.,calcium_clearance_scale=8.)
    assert p.ca.dtype==torch.float32 and not bool(o.s.any())
    assert bool((p.ca>0).all())
    torch.testing.assert_close(p.ca,torch.full_like(p.ca,3.*math.exp(-40.)),rtol=2e-7,atol=0.)


def test_actual_spike_adds_exactly_one_after_clearance_not_before():
    p=USNeuronPool(3,USNeuronCfg(tau_ca=.3,stochastic=False));p.reset_state(1,dtype=torch.float64)
    p.ca.fill_(3.);z=torch.zeros(1,3,dtype=torch.float64)
    o=p.step(z,z,z,i_ext=120.,calcium_clearance_scale=8.,capture_refractory_dwell=True)
    assert bool((o.s==1).all())
    expected=torch.full_like(p.ca,3.*math.exp(-8./.3)+1.)
    torch.testing.assert_close(p.ca,expected,rtol=1e-14,atol=0.)
    assert o.refractory_dwell_summary['emitted_supra_count']==3


def test_native_integrated_nrem_with_accelerated_ca_and_expiring_refractory():
    c=reduced(83);c.learning_enabled=False;c.scco_metabolic_mode='calcium';c.chemistry.request_sleep()
    for col in c.moe_cortex.columns:
        col.pyr.cfg.tau_ca=.2;col.pyr.ca.fill_(3.);col.pyr.refr.fill_(1.)
    out=c.life.tick(c,torch.ones(64),capture_refractory_dwell=True)
    assert c.chemistry.phase=='nrem' and c.chemistry.tick==1
    assert out.active_expert_ids
    for cid in out.active_expert_ids:
        col=c.moe_cortex.columns[cid]; p=col.pyr
        assert float(col._mod_ctx['scco_ca_scale'])==8.
        assert not bool(col._last_s.any()) and bool((p.refr==0).all())
        assert bool((p.ca>0).all())
        torch.testing.assert_close(p.ca,torch.full_like(p.ca,3.*math.exp(-40.)),rtol=2e-7,atol=0.)


def test_idle_projection_scales_before_product_overflow_when_effective_ratio_is_moderate():
    p=USNeuronPool(2,USNeuronCfg(tau_ca=1e308,stochastic=False));p.reset_state(1,dtype=torch.float64)
    p.ca.fill_(3.);before=digest(p)
    projected=p.project_idle_state(1e308,calcium_clearance_scale=8.)
    expected=torch.full_like(p.ca,3.*math.exp(-8.))
    assert torch.equal(projected['ca'],expected) and digest(p)==before
    p.advance_idle(1e308,calcium_clearance_scale=8.)
    assert torch.equal(p.ca,expected)
