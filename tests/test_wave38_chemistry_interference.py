"""Wave38 near-coincident filter, attenuation and phase-boundary contracts."""
from decimal import Decimal, localcontext
import math
import pytest
import torch

from ziwago.config import ChemistryCfg
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig


@pytest.mark.parametrize("gap",[1.01e-12,2e-12,1e-10])
def test_near_coincident_nonzero_difference_accurate_at_one_ms(gap):
    k=.0005; r=k+gap
    p=OrganismPhysiology(1,PhysiologyConfig(process_s_tau_ms=1/k,
                                           ado_clearance_tau_ms=1/r))
    p.zone_ado.fill_(.5)
    receipt=p.advance(torch.zeros(1))
    with localcontext() as ctx:
        ctx.prec=80
        K=Decimal(1./p.physiology_cfg.process_s_tau_ms)
        R=Decimal(1./p.physiology_cfg.ado_clearance_tau_ms)
        expected=float(Decimal(".5")*K*((-R).exp()-(-K).exp())/(K-R))
    assert receipt["ado"]==pytest.approx(expected,rel=2e-13,abs=0.)
    assert p.tick==1 and p.time_ms==1.


def _extreme_gain():
    p=OrganismPhysiology(1,chemistry_cfg=ChemistryCfg(
        alpha_da=1e308,beta_ne=1e308,kappa_ecb=1.))
    p.s.da=2.;p.s.ne=2.
    return p


def test_closed_ecb_gate_is_zero_even_if_finite_coefficients_sum_overflows():
    p=_extreme_gain()
    p.s.ecb=1.2
    assert p.f_mod()==0.


def test_zero_energy_multiplier_is_zero_even_if_finite_coefficients_sum_overflows():
    p=_extreme_gain()
    assert p.f_mod(0.)==0.


def test_representable_attenuated_gain_with_overflowing_raw_drive():
    p=_extreme_gain()
    p.s.ecb=.9
    with localcontext() as ctx:
        ctx.prec=80
        expected=float((Decimal(p.cfg.alpha_da)*2+Decimal(p.cfg.beta_ne)*2)*Decimal(1.-p.s.ecb))
    assert p.f_mod()==pytest.approx(expected,rel=1e-14,abs=0.)


def test_unrepresentable_final_gain_fails_explicitly():
    p=_extreme_gain()
    with pytest.raises(ValueError,match="plasticity gain"):
        p.f_mod()


def test_advance_rejects_nonrepresentable_reachable_gain_before_state_commit():
    p=_extreme_gain()
    # Gate is closed *now*, but attenuation may change over the physical
    # interval. The reachable raw envelope is not safe for a live advance.
    p.s.ecb=1.2
    before=p.zone_atp.clone()
    with pytest.raises(ValueError,match="reachable unattenuated"):
        p.advance(torch.ones(1))
    assert p.tick==0 and p.time_ms==0 and not p.last_inputs
    torch.testing.assert_close(p.zone_atp,before,rtol=0,atol=0)


def test_extreme_but_representable_reachable_gain_not_arbitrarily_clipped():
    p=OrganismPhysiology(1,chemistry_cfg=ChemistryCfg(alpha_da=1e308,beta_ne=0.))
    receipt=p.advance(torch.zeros(1))
    assert receipt["f_mod"]==5e307 and p.tick==1


@pytest.mark.parametrize("phase,dwell_name",[("rem","rem_duration_ms"),("nrem","nrem_min_ms")])
def test_known_positive_phase_boundary_must_advance_physical_time_before_commit(phase,dwell_name):
    p=OrganismPhysiology(1)
    p.time_ms=1e15
    p.phase=phase;p.is_awake=False
    dwell=getattr(p.physiology_cfg,dwell_name)
    p.phase_elapsed_ms=math.nextafter(dwell,0.)
    gap=dwell-p.phase_elapsed_ms
    assert gap>0. and p.time_ms+gap==p.time_ms
    before=p.zone_atp.clone()
    with pytest.raises(ValueError,match="represented physiology clock"):
        p.advance(torch.zeros(1),dt_ms=1.)
    assert p.tick==0 and p.time_ms==1e15 and p.phase==phase and not p.phase_events
    assert p.phase_elapsed_ms==math.nextafter(dwell,0.)
    torch.testing.assert_close(p.zone_atp,before,rtol=0,atol=0)


def test_representable_phase_boundary_still_has_correct_time():
    p=OrganismPhysiology(1)
    p.phase="rem";p.is_awake=False
    p.phase_elapsed_ms=p.physiology_cfg.rem_duration_ms-.125
    receipt=p.advance(torch.zeros(1),dt_ms=1.)
    assert p.phase_events[0]["time_ms"]==.125
    assert receipt["phase"]=="awake" and p.time_ms==1 and p.tick==1


@pytest.mark.parametrize("axis",["ach","no","lactate"])
def test_direct_bundle_rejects_nonfinite_readout_before_owner_tick(axis):
    p=OrganismPhysiology(1)
    setattr(p.s,axis,float("nan"))
    with pytest.raises(ValueError,match="chemical bundle"):
        p.bundle()
    assert p.tick==0 and p.time_ms==0


@pytest.mark.parametrize("pool",["atp","pressure"])
def test_direct_modulator_does_not_publish_invalid_energy_or_pressure(pool):
    p=OrganismPhysiology(1)
    if pool=="atp":p.zone_atp.fill_(float("nan"))
    else:p.process_s=float("nan")
    with pytest.raises(ValueError,match="energy and pressure"):
        p.f_mod()
