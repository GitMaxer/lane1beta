"""Native scalar-read packing: exact original scalar-reduction oracle.

The packing should change transfer grouping only, not tensor reductions,
receipt values, state writes or optional instrumentation admission.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.multirate import MinicolumnStateHierarchy
from ziwago.cortex.next16_core import (
    FusiZenkeCascadeMetaplasticityShield, TwoCompartmentLarkumMicrocircuit,
)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
def test_shield_packed_stats_match_scalar_oracle(device, dtype):
    owner = FusiZenkeCascadeMetaplasticityShield(d_dend=8)
    owner._ensure(torch.ones(8, 4, dtype=dtype, device=device), None)
    owner.u_slow.copy_(torch.tensor([-0., 0., 0.1, 0.3, 0.4, 1., 3., 4.],
                                    dtype=dtype, device=device))
    slow = owner.u_slow.clone()
    att = owner._attenuation(slow)
    oracle = {
        'rows': 8,
        'trace_mean': round(float(slow.mean().item()), 6),
        'trace_max': round(float(slow.max().item()), 6),
        'trace_min': round(float(slow.min().item()), 6),
        'attenuation_mean': round(float(att.mean().item()), 6),
        'attenuation_min': round(float(att.min().item()), 6),
        'attenuation_median': round(float(att.median().item()), 6),
        'frozen_rows_lt_1e3': int((att < 1e-3).sum().item()),
        'protected_rows_lt_1e2': int((att < 1e-2).sum().item()),
        'attenuation_floor': round(float(1.0 / (1.0 + owner.kappa_shield * owner.trace_cap)), 6),
    }
    actual = owner.stats()
    assert actual == oracle
    for k in ('trace_min', 'trace_mean', 'attenuation_min'):
        assert math.copysign(1., actual[k]) == math.copysign(1., oracle[k])
    assert torch.equal(owner.u_slow, slow)
    assert torch.equal(torch.signbit(owner.u_slow), torch.signbit(slow))


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('learn', [False, True])
@pytest.mark.parametrize('cold', [False, True])
def test_larkum_packed_scalar_and_actual_state_parity(device, learn, cold):
    g = torch.Generator().manual_seed(7)
    owner = TwoCompartmentLarkumMicrocircuit(d_vec=16)
    x = (torch.zeros(16) if cold else torch.randn(16, generator=g)).to(device)
    top = torch.randn(16, generator=g).to(device)
    basal_w, sst_w = owner.w_basal_soma.to(device), owner.w_sst_pred.to(device).clone()
    basal = F.normalize(x.float() @ basal_w + 1e-8, p=2, dim=-1)
    apical = F.normalize(top.float() + 1e-8, p=2, dim=-1)
    error = apical - basal @ sst_w
    depol = float(torch.dot(basal, apical).clamp(min=0.).item())
    unblock = 1. / (1. + (1.2/3.57)*math.exp(-3.5*depol))
    drive = float(apical.norm().item()) * unblock * (0.5 + 0.5*depol)
    burst = bool(float(basal.norm().item()) > 0.5 and drive > owner.theta_ca)
    gain = 1.65 if burst else 1.
    output = F.normalize(basal + 0.45*gain*error + 1e-8, p=2, dim=-1)
    if learn:
        sst_w.add_(0.05 * torch.outer(basal, error))
    actual = owner.step_microcircuit(x, top, learn_sst=learn)
    assert torch.equal(actual['u_soma'], output)
    assert torch.equal(actual['v_basal'], basal)
    assert torch.equal(actual['apical_prediction_error'], error)
    assert torch.equal(owner.w_sst_pred, sst_w)
    assert actual['apical_prediction_error_norm'] == round(float(error.norm().item()), 4)
    assert actual['urbanczik_senn_error_norm'] == round(float((output-basal).norm().item()), 4)
    assert actual['mg_unblock_factor'] == round(unblock, 4)
    assert actual['bac_burst_flag'] is burst
    assert actual['burst_gain'] == gain
    # The packed path still gates malformed inputs before computation.
    with pytest.raises(ValueError, match='finite'):
        owner.step_microcircuit(torch.full_like(x, float('nan')), top)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_dwell_physical_stats_keep_native_float32_reductions(dtype):
    pool = USNeuronPool(3, USNeuronCfg(stochastic=False, tau_ca=.3))
    pool.reset_state(2, dtype=dtype)
    pool.ca.copy_(torch.tensor([[1., 2., 3.], [3., 2., 1.]], dtype=dtype))
    pool.refr.fill_(1.)
    ca_before = pool.ca.detach().float().clone()
    atp_before = pool.energy.detach().float().clone()
    z = torch.zeros(2, 3, dtype=dtype)
    actual = pool.step(z, z, z, i_ext=120., capture_refractory_dwell=True)
    receipt = actual.refractory_dwell_summary
    ca = pool.ca.detach().float()
    atp = pool.energy.detach().float()
    for key, value in {
        'ca_before_mean': ca_before.mean(), 'ca_after_mean': ca.mean(),
        'ca_delta_mean': (ca-ca_before).mean(), 'ca_after_min': ca.min(), 'ca_after_max': ca.max(),
        'atp_before_mean': atp_before.mean(), 'atp_after_mean': atp.mean(),
        'atp_delta_mean': (atp-atp_before).mean(), 'atp_after_min': atp.min(), 'atp_after_max': atp.max(),
    }.items():
        assert receipt[key] == float(value.item())
    assert receipt['qualifying_count'] == 6 and receipt['emitted_supra_count'] == 0


@pytest.mark.parametrize('with_conductance', [False, True])
def test_multirate_packed_wakeup_stats_match_recorded_scalars(with_conductance):
    h = MinicolumnStateHierarchy(4, 4, cold_silence_ticks=2, warm_silence_ticks=1)
    q = dict(afferent_drive=torch.zeros(1,4), spikes=torch.zeros(1,4),
             v_s=torch.full((1,4),-65.), adapt=torch.zeros(1,4))
    known = {f'g_{k}': torch.tensor([[0., 0.1, 0.2, val]])
             for k, val in (('ampa',0.4),('nmda',0.5),('gaba',0.9))}
    g = known if with_conductance else {}
    for tick in (1, 2):
        h.update_tiers(tick, **q, **g)
    exp = {k:float(v.max().item()) for k,v in known.items()}
    h.update_tiers(3, **{**q, 'afferent_drive':torch.ones(1,4)}, **g)
    assert h.last_wakeup['conductances_known'] is with_conductance
    for k in ('ampa', 'nmda', 'gaba'):
        assert h.last_wakeup[f'g_{k}_sleep_used'] == (exp[f'g_{k}'] if with_conductance else 0.)
