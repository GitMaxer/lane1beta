import math

import torch

from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.cortex.voltage_trace import direct_injection


def _neuron(cfg=None):
    cfg = cfg or USNeuronCfg(stochastic=False, background_poisson_hz=0.0)
    pool = USNeuronPool(2, cfg, name="voltage-physics-test")
    pool.reset_state(1)
    return pool


def _step(pool, g_ampa, integration_factors=None):
    zeros = torch.zeros_like(g_ampa)
    return pool.step(
        g_ampa, zeros, zeros, i_ext=zeros,
        integration_factors=integration_factors,
    )


def test_real_neuron_reports_integration_factors_matching_independent_equations():
    cfg = USNeuronCfg(
        stochastic=False, background_poisson_hz=0.0, dt=1.0,
        c_m=1.2, g_l=0.2, g_d=0.3, g_a=0.1,
        tau_d=4.0, tau_d_apical=6.0, e_l=-70.0, e_exc=0.0,
    )
    pool = _neuron(cfg)
    g_ampa = torch.tensor([[0.15, 0.35]])
    measured = {}
    _step(pool, g_ampa, integration_factors=measured)

    # Independent evaluation from the configured conductances and actual input.
    g_d_tot = cfg.g_l + cfg.g_d + g_ampa
    tau_d_eff = cfg.c_m * min(20.0, cfg.tau_d) / g_d_tot
    qd = torch.exp(-cfg.dt / tau_d_eff)
    g_a_tot = cfg.g_l + cfg.g_a
    tau_a_eff = cfg.c_m * cfg.tau_d_apical / g_a_tot
    qa = math.exp(-cfg.dt / tau_a_eff)
    g_tot = cfg.g_l + cfg.g_d + cfg.g_a
    tau_s = cfg.c_m / g_tot
    qs = math.exp(-cfg.dt / tau_s)
    ds = (1.0 - qs) / g_tot
    dd = (1.0 - qd) / g_d_tot

    expected = {
        "d_keep": qd,
        "a_keep": torch.full_like(g_ampa, qa),
        "s_keep": torch.full_like(g_ampa, qs),
        "d_from_s": cfg.g_d * dd,
        "a_from_s": torch.full_like(g_ampa, cfg.g_a * (1.0 - qa) / g_a_tot),
        "s_from_d": torch.full_like(g_ampa, cfg.g_d * ds),
        "s_from_a": torch.full_like(g_ampa, cfg.g_a * ds),
        "d_input": dd * (cfg.e_exc - cfg.e_l),
    }
    for key, value in expected.items():
        torch.testing.assert_close(measured[key], value)
    assert measured["down"].dtype == torch.bool
    assert measured["reset"].dtype == torch.bool
    assert not measured["down"].any()
    assert not measured["reset"].any()


def test_direct_injection_matches_contactwise_and_directional_calculation():
    x = torch.tensor([[1.0, -2.0, 0.5]])
    weight = torch.tensor([[0.25, -0.5, 0.4], [0.5, -0.25, 0.2]])
    drive = x @ weight.t()
    factors = {"d_input": torch.tensor([[0.2, 0.4]])}
    gain = torch.tensor([[1.5, 0.5]])

    actual = direct_injection(x, weight, drive, None, gain, factors)

    scale = factors["d_input"] * gain
    expected_contacts = weight * x
    expected_contacts = expected_contacts * scale[0, :, None]
    direction = x / torch.linalg.vector_norm(x, dim=1, keepdim=True)
    expected_direction = direction.expand(2, -1) * (drive[0, :, None] * scale[0, :, None])
    expected = torch.stack((expected_contacts, expected_direction), dim=1)
    torch.testing.assert_close(actual, expected)


def test_first_step_from_rest_has_expected_direct_ampa_basal_voltage_increment():
    cfg = USNeuronCfg(
        stochastic=False, background_poisson_hz=0.0, dt=1.0,
        c_m=1.0, g_l=0.2, g_d=0.3, g_a=0.1,
        tau_d=4.0, tau_d_apical=6.0, e_l=-70.0, e_exc=0.0,
    )
    pool = _neuron(cfg)
    g_ampa = torch.tensor([[0.2, 0.4]])
    factors = {}
    out = _step(pool, g_ampa, integration_factors=factors)

    g_d_tot = cfg.g_l + cfg.g_d + g_ampa
    qd = torch.exp(-cfg.dt * g_d_tot / (cfg.c_m * min(20.0, cfg.tau_d)))
    # From rest, only the delivered AMPA conductance displaces the basal
    # equilibrium. The measured d_input is that exact voltage increment/unit g.
    expected_increment = (1.0 - qd) / g_d_tot * g_ampa * (cfg.e_exc - cfg.e_l)
    torch.testing.assert_close(out.v_d - cfg.e_l, expected_increment)
    torch.testing.assert_close(out.v_d - cfg.e_l, factors["d_input"] * g_ampa)


def test_collecting_integration_factors_does_not_change_neuron_output_or_state():
    cfg = USNeuronCfg(
        stochastic=False, background_poisson_hz=0.0, dt=1.0,
        c_m=1.0, g_l=0.2, g_d=0.3, g_a=0.1,
        tau_d=4.0, tau_d_apical=6.0,
    )
    plain = _neuron(cfg)
    observed = _neuron(cfg)
    g_ampa = torch.tensor([[0.1, 0.2]])
    ordinary_out = _step(plain, g_ampa)
    factors = {}
    measured_out = _step(observed, g_ampa, integration_factors=factors)

    for field in ("s", "v_s", "v_s_pre_reset", "v_d", "v_a", "rate_d",
                  "error", "energy", "ca", "theta_eff"):
        torch.testing.assert_close(getattr(measured_out, field), getattr(ordinary_out, field))
    for field in ("v_s", "v_d", "v_a", "theta", "refr", "ca", "energy", "ado_i",
                  "noise", "m_gate", "m_baseline", "r_ip", "ip_gain", "theta_base",
                  "down_phase_mask", "last_i_ff", "last_i_fb", "last_i_inh"):
        torch.testing.assert_close(getattr(observed, field), getattr(plain, field))
    assert factors
