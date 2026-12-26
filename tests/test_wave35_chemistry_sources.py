"""Numerical source/rate/phase and entirely offline spatial audit cases."""
from decimal import Decimal, localcontext
import math
import pytest
import torch
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig
from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.chemistry.volume import VolumeTransmission
from tools.probes.volume_source_ledger import no_budget, release_covariance


def test_coincident_fast_pressure_filter_does_not_invent_full_pressure():
    p=OrganismPhysiology(1,PhysiologyConfig(ado_clearance_tau_ms=1e-308,
        process_s_tau_ms=1e-308,sleep_ado_clearance_multiplier=1.))
    receipt=p.advance(torch.zeros(1),dt_ms=10.)
    assert p.process_s==0. and receipt["ado"]==0.
    assert p.phase=="awake"


@pytest.mark.parametrize("kwargs",[{"atp_recovery_tau_ms":1e100,"sleep_recovery_multiplier":1e-300},
    {"ado_clearance_tau_ms":1e100,"sleep_ado_clearance_multiplier":1e-300}])
def test_idle_sleep_rate_underflow_rejected_before_ticking(kwargs):
    p=OrganismPhysiology(1,PhysiologyConfig(**kwargs))
    p.request_sleep()
    before=p.telemetry()
    with pytest.raises(ValueError,match="physiology clock or rates"):
        p.advance(torch.zeros(1))
    assert p.telemetry()==before


@pytest.mark.parametrize("dt,prod",[(1e-15,0.0004),(1e-8,1e6),(1e-7,1e12)])
def test_tiny_dt_held_sources_against_high_precision_exact_formula(dt,prod):
    p=OrganismPhysiology(1,PhysiologyConfig(ado_production_per_ms=prod))
    p.zone_atp.zero_()
    p.advance(torch.ones(1),dt_ms=dt)
    # Decimal oracle for the constant-load linear subsystem, independent
    # of the newly implemented series or stable ratios.
    with localcontext() as ctx:
        ctx.prec=100
        t=Decimal(dt)
        recover=Decimal(1.)/Decimal(p.physiology_cfg.atp_recovery_tau_ms)
        atp_rate=recover+Decimal(p.physiology_cfg.atp_burn_per_ms)
        ao=Decimal(prod)+Decimal(1.)/Decimal(p.physiology_cfg.ado_clearance_tau_ms)
        k=Decimal(1.)/Decimal(p.physiology_cfg.process_s_tau_ms)
        target=Decimal(prod)/ao
        expected_atp=recover/atp_rate*(1-(-atp_rate*t).exp())
        expected_ado=target*(1-(-ao*t).exp())
        expected_s=target*(1-(-k*t).exp()-k*((-ao*t).exp()-(-k*t).exp())/(k-ao))
    assert float(p.zone_atp[0])==pytest.approx(float(expected_atp),rel=2e-12,abs=0.)
    assert float(p.zone_ado[0])==pytest.approx(float(expected_ado),rel=2e-12,abs=0.)
    assert p.process_s==pytest.approx(float(expected_s),rel=2e-12,abs=0.)


@pytest.mark.parametrize("tau",[0.,-1.,float("nan"),float("inf")])
def test_invalid_bdnf_tau_cannot_modify_prior_extended_axes(tau):
    c=ExtendedChemistry();c.tau_bdnf_s=tau
    before=vars(c.l).copy()
    with pytest.raises(ValueError,match="BDNF time constant"):
        c.update(.4,.5,.5,.5,.5,.5)
    assert vars(c.l)==before


@pytest.mark.parametrize("position",[0,32,63])
def test_no_source_ledger_explains_finite_domain_truncation(position):
    v=VolumeTransmission(64)
    ca=torch.zeros(64);ca[position]=1.
    before=v.no.clone()
    out=v.step(ca,torch.zeros_like(ca))
    ledger=no_budget(before,ca,out,v.kernel,tau_ms=v.tau_no)
    assert abs(ledger["closure_residual"])<1e-7
    if position==32:
        assert abs(ledger["truncated_source"])<1e-7
    else:
        assert ledger["truncated_source"]>0.4*ledger["nominal_held_source"]
    torch.testing.assert_close(v.no,out,atol=0,rtol=0)
    # No-source interval is ordinary decay, not a source budget leak.
    before=out.clone();after=v.step(torch.zeros(64),torch.zeros(64),dt_ms=1000.)
    ledger=no_budget(before,torch.zeros(64),after,v.kernel,dt_ms=1000.,tau_ms=v.tau_no)
    assert ledger["nominal_held_source"]==0.
    assert abs(ledger["closure_residual"])<1e-7


def test_release_covariance_accounts_for_zone_pairing_and_mask():
    e=torch.tensor([.2,.9],dtype=torch.float64)
    a=torch.tensor([.05,.8],dtype=torch.float64)
    before=(e.clone(),a.clone())
    x,y=release_covariance(e,a),release_covariance(e,a.flip(0))
    assert x["mean_atp"]==y["mean_atp"] and x["mean_ado"]==y["mean_ado"]
    assert x["mean_field_product"]==y["mean_field_product"]
    assert y["mean_release"]>2.6*x["mean_release"]
    assert abs(x["closure_residual"])<1e-15 and abs(y["closure_residual"])<1e-15
    subset=release_covariance(e,a,active_mask=torch.tensor([True,False]))
    assert subset["selected_zones"]==1 and subset["covariance_atp_retention"]==0.
    torch.testing.assert_close(e,before[0],rtol=0,atol=0)
    torch.testing.assert_close(a,before[1],rtol=0,atol=0)
