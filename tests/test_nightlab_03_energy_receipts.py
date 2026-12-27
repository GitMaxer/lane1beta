"""Night Lab 03: dormant pump and chronological Ca receipts, offline only."""

import copy
import math

import pytest
import torch

from test_scco_integration import reduced
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.nightlab_round03_energy import (
    audit_receipts, capture_anchor, capture_frame, run_native_fixture,
)


def _zone(report, tick, cid=2):
    return report['frames'][tick-1]['zones'][cid]


def test_constant_phase_native_dormant_charge_gap_and_real_reactivation():
    report=run_native_fixture('nrem_all','calcium_costly')['report']
    total=report['totals'][2]
    assert total['dormant_ticks']==14 and report['tick_count']==16
    # Independent closed form over m identical dormant intervals. The probe
    # uses chronology, not this geometric formula.
    m,k,dt,tau,c0,cost=14,8.,1.,400.,3.,4.
    first=c0*math.exp(-dt/tau)*(-math.expm1(-(k-1)*dt/tau))*cost
    expected_debt=first*(-math.expm1(-k*dt*m/tau))/(-math.expm1(-k*dt/tau))
    assert total['dormant_counterfactual_pump_load_ms']==pytest.approx(expected_debt,rel=1e-14)
    assert total['dormant_counterfactual_pump_load_ms']>2.56
    for tick in range(1,15):
        row=_zone(report,tick); native=row['native']
        assert native['active'] is False and native['explicit_pump_load']==0.
        assert native['observed_load']==.05 and native['observed_ca'] is None
        assert native['physiology_input_ca_value']==0.0  # actual model input, not measured dormant Ca
        assert native['active_removed_receipt'] is None
        assert native['atp_mirror_match'] and native['ado_mirror_match']
        assert abs(row['latest_held_projection_error'])<5e-7
        assert abs(native['raw_load_reconstruction_error'])<1e-14
    active=_zone(report,15)
    assert active['native']['active'] and active['native']['emitted_mean']==0.
    assert active['native']['atp_mirror_match'] and active['native']['ado_mirror_match']
    assert abs(active['materialized_ca_error'])<5e-7
    assert active['native']['explicit_pump_load']==pytest.approx(active['chronological_pump_load'],rel=1e-6)
    assert active['native']['raw_load_reconstruction_error']==pytest.approx(0.,abs=1e-14)
    # Subsequent apply receipt contains exactly the preceding observation.
    assert _zone(report,16)['native']['raw_load_applied']==active['native']['observed_load']


def test_awake_to_nrem_mixed_dormancy_latest_phase_underestimates_ordinary_ca():
    report=run_native_fixture('mixed','calcium_costly')['report']
    row14,row15=_zone(report,14),_zone(report,15)
    assert report['frames'][7]['phase']=='awake' and report['frames'][8]['phase']=='nrem'
    expected=3.*math.exp(-(8.+6.*8.)/400.)
    assert row14['chronological_ca_after']==pytest.approx(expected,rel=1e-14)
    assert row14['native']['latest_held_projection']==pytest.approx(3.*math.exp(-14.*8./400.),rel=2e-7)
    assert row15['native']['active'] and row15['native']['emitted_mean']==0.
    assert row15['chronological_ca_after']==pytest.approx(expected*math.exp(-8./400.),rel=1e-14)
    ratio=row15['native']['stored_ca']/row15['chronological_ca_after']
    assert ratio==pytest.approx(math.exp(-(8.-1.)*8./400.),rel=2e-7)
    assert row15['materialized_ca_error']<-.33  # genuine native trace, not merely stale owner observation
    assert report['totals'][2]['dormant_counterfactual_pump_load_ms']==pytest.approx(1.162366185670105)
    # Isolate one delayed pump-only input into the held physiological model,
    # independently checking its baseline reproduces native ATP/Ado.
    sensitivity=row15['sensitivity']
    assert sensitivity['status']=='one_step_isolated_pump_only'
    assert sensitivity['baseline_error']<=2e-13
    assert sensitivity['applied_load']==.05
    assert sensitivity['hypothetical_applied_load']==pytest.approx(.23417203453613278)
    assert sensitivity['atp_delta']<0<sensitivity['ado_delta']
    assert sensitivity['atp_delta']==pytest.approx(-3.6819013830902136e-5,rel=1e-9)
    assert sensitivity['ado_delta']==pytest.approx(7.362565773350038e-5,rel=1e-9)
    # No extra physical event inserted and the native ATP owner remains authoritative.
    assert row15['native']['atp_mirror_match'] and row15['native']['ado_mirror_match']


@pytest.mark.parametrize('case',['nrem_all','mixed'])
def test_off_control_has_no_extra_pump_gap_and_correct_reactivation(case):
    report=run_native_fixture(case,'off')['report']
    assert report['totals'][2]['dormant_counterfactual_pump_load_ms']==0.
    assert report['totals'][2]['native_active_pump_load_ms']==0.
    assert abs(_zone(report,15)['materialized_ca_error'])<5e-7


def test_always_active_control_calculates_only_native_current_pump_not_double_charge():
    report=run_native_fixture('always_active','calcium_costly')['report']
    assert report['totals'][2]['dormant_ticks']==0
    assert report['totals'][2]['dormant_counterfactual_pump_load_ms']==0.
    for tick in range(1,17):
        r=_zone(report,tick);n=r['native']
        assert n['active'] and n['observed_ca'] is not None
        assert n['explicit_pump_load']==pytest.approx(r['chronological_pump_load'],rel=2e-6)
        assert abs(n['raw_load_reconstruction_error'])<1e-14
        assert abs(r['materialized_ca_error'])<1e-6


def test_observer_native_state_and_event_hashes_equal_plain_run():
    observed=run_native_fixture('mixed','calcium_costly',digest_each_tick=True)
    plain=run_native_fixture('mixed','calcium_costly',capture=False,digest_each_tick=True)
    assert len(observed['raw_hashes'])==16
    assert observed['raw_hashes']==plain['raw_hashes']


def _captured_two_frames():
    c=reduced(91,zones=3,width=32);c.learning_enabled=False
    before=data_sha256(c.export_runtime_state())
    a=capture_anchor(c)
    assert a['raw_state_sha256']==before and data_sha256(c.export_runtime_state())==before
    out=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    before=data_sha256(c.export_runtime_state());f1=capture_frame(c,out)
    assert data_sha256(c.export_runtime_state())==before
    with pytest.raises(ValueError,match='dormant history'):
        capture_anchor(c)
    nxt=c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    with pytest.raises(ValueError,match='stale'):
        capture_frame(c,out)
    before=data_sha256(c.export_runtime_state());f2=capture_frame(c,nxt)
    assert data_sha256(c.export_runtime_state())==before
    return a,[f1,f2]


@pytest.mark.parametrize('mutation',['missing_tick','duplicate_zone','future_load','stale_dormant_pump','hidden_dormant_ca','invented_spike'])
def test_offline_audit_rejects_missing_or_misaddressed_energy_receipts(mutation):
    a,frames=_captured_two_frames();bad=copy.deepcopy(frames)
    valid=audit_receipts(a,frames)
    if mutation=='missing_tick':bad=bad[1:]
    elif mutation=='duplicate_zone':bad[0]['zones'][2]['zone']=1
    elif mutation=='future_load':bad[1]['zones'][2]['raw_load_applied']=bad[1]['zones'][2]['observed_load']+1.
    elif mutation=='stale_dormant_pump':bad[0]['zones'][2]['active_removed_receipt']=.5
    elif mutation=='hidden_dormant_ca':bad[0]['zones'][2]['observed_ca']=1.
    else:bad[0]['zones'][2]['emitted_mean']=.25
    with pytest.raises(ValueError):
        audit_receipts(a,bad)
    assert audit_receipts(a,frames)==valid
