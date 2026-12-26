import copy
import numpy as np
import pytest
import torch
from test_v19_spiking_language import tiny_core
from tools.probes.metabolic_delivery_ledger import atp_interval_flux,audit_delivery_cost
from ziwago.organism.trainer_handoff import data_sha256


def _quadrature(fn, lo, hi):
    # Independent Gaussian quadrature, without a new SciPy CI dependency.
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t = lo + (hi-lo) * (nodes+1) / 2
    return float((hi-lo) / 2 * np.dot(weights, fn(t)))


def test_analytic_flux_matches_independent_quadrature_and_endpoint():
    for dt in (1e-8,1.,25.,100.):
        r=.00017;b=.0002
        for a,L in ((0.,.7),(.4,2.),(1.,.1)):
            use,rec,end=atp_interval_flux([a],[L],dt_ms=dt,recovery_per_ms=r,burn_per_load_ms=b)
            rate=r+b*L;eq=r/rate
            f=lambda t:a*np.exp(-rate*t)+eq*(-np.expm1(-rate*t))
            assert use[0]==pytest.approx(_quadrature(lambda t:b*L*f(t),0,dt),rel=1e-10,abs=1e-24)
            assert rec[0]==pytest.approx(_quadrature(lambda t:r*(1-f(t)),0,dt),rel=1e-7,abs=1e-23)
            assert end[0]==pytest.approx(f(dt),abs=1e-15)


def observations(n=5):
    c=tiny_core();c.enable_integrated_organism();c.life.training_active=False;rows=[]
    for i in range(n):
        obs=dict(atp_before=c.chemistry.zone_atp.clone(),phase_before=c.chemistry.phase,phase_events_before=len(c.chemistry.phase_events),time_before_ms=c.chemistry.time_ms)
        out=c.life.tick(c,torch.eye(64)[i]*.2)
        obs.update(frame=out.zone_event_frames[0],telemetry=copy.deepcopy(c.life.last_tick),atp_after=c.chemistry.zone_atp.clone(),phase_events_after=len(c.chemistry.phase_events));rows.append(obs)
    p=c.chemistry.physiology_cfg
    return c,rows,dict(recovery_tau_ms=p.atp_recovery_tau_ms,burn_per_load_ms=p.atp_burn_per_ms,sleep_recovery_multiplier=p.sleep_recovery_multiplier)


def test_native_actual_ledger_checks_t_minus_one_and_preserves_state():
    c,rows,kwargs=observations();before=data_sha256(c.export_runtime_state());report=audit_delivery_cost(rows,**kwargs)
    assert report['linked_intervals']==4 and report['max_endpoint_residual']<5e-12
    assert report['last_delivery_cost_unobserved'] and report['first_interval_unattributed']
    assert report['causal_effect_proven'] is False
    assert data_sha256(c.export_runtime_state())==before
    for zone in report['zones']:
        assert zone['matched_model_burn']>=0
        assert zone['prior_fresh_deliveries']>=0


@pytest.mark.parametrize('bad',['future','wrong_load','phase','bad_state','missing_row'])
def test_ledger_rejects_unpaired_or_inconsistent_evidence(bad):
    c,rows,kwargs=observations()
    if bad=='future':rows[1]['telemetry']['load_applied_source_tick']+=1
    if bad=='wrong_load':rows[1]['telemetry']['load_applied'][0]+=.001
    if bad=='phase':rows[1]['phase_events_after']+=1
    if bad=='bad_state':rows[1]['atp_before'][0]*=.9
    if bad=='missing_row':del rows[1]
    with pytest.raises(ValueError):audit_delivery_cost(rows,**kwargs)
