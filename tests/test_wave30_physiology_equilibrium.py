"""Read-only diagnostic math versus actual reduced physiology, not G3 evidence."""
import math
import pytest
from ziwago.organism.physiology import OrganismPhysiology,PhysiologyConfig
from ziwago.config import ChemistryCfg
from tools.probes.physiology_equilibrium import switch_uniqueness_bound, _equilibrium, load_envelope,stationary_state

@pytest.mark.parametrize('drive',[0.,.5,1.])
@pytest.mark.parametrize('pressure',[0.,.2,.6,.7,1.])
def test_bound_and_equilibrium_match_native_switch_target(drive,pressure):
    phy=OrganismPhysiology(1);p,c=phy.physiology_cfg,phy.cfg
    eq=_equilibrium(p,c,pressure,drive)
    assert eq['bound']<1 and eq['equilibrium_residual']<1e-14
    targets=phy._switch_targets(pressure,eq['vlpo'],eq['ox'],drive)
    assert targets==pytest.approx((eq['vlpo'],eq['ox']),abs=2e-15)
    assert max(eq['jacobian_eigenvalues_per_ms'])<0

def test_stationary_load_envelope_exposes_budget_gap_not_a_phase_override():
    p,c=PhysiologyConfig(),ChemistryCfg()
    e=load_envelope(p,c,0.)
    assert e['switch_uniqueness_bound']==pytest.approx(.518219084679,rel=1e-8)
    assert e['awake_global_pressure_gate_load']==pytest.approx(.625)
    assert e['sleep_constant_load_atp_recovery_limit']==pytest.approx(.625)
    assert .7<e['stationary_sleep_trigger_load']<.8
    row=stationary_state(p,c,.7)
    assert row['awake_pressure_or_energy_gate_closed'] and not row['awake_sleep_transition_eligible']
    assert stationary_state(p,c,.8)['awake_sleep_transition_eligible']
    assert row['asleep_atp_star']<p.atp_wake_threshold

def test_inconclusive_uniqueness_does_not_claim_multistability():
    p=PhysiologyConfig(vlpo_ox_inhibition=20.);c=ChemistryCfg()
    assert switch_uniqueness_bound(p.vlpo_ox_inhibition,p.ox_vlpo_inhibition,1.)>1
    assert _equilibrium(p,c,.6,1.)['status']=='UNIQUENESS_NOT_CERTIFIED'
    assert load_envelope(p,c,1.)['stationary_sleep_trigger_load'] is None

def test_held_load_actual_integrator_reaches_awake_closed_gate_and_sleep_recovery_limit():
    from tools.probes.physiology_equilibrium import simulate_fixture
    awake=simulate_fixture(.7,0.,duration_ms=40000.)
    assert awake['final_phase']=='awake' and not awake['phase_events'] and awake['f_mod']==0.
    assert awake['pressure']==pytest.approx(.62686567164,abs=1e-5)
    sleeping=simulate_fixture(.8,0.,duration_ms=40000.)
    assert sleeping['final_phase']=='nrem' and sleeping['f_mod']==0.
    assert sleeping['atp']==pytest.approx(.75757575757,abs=1e-5)

def test_source_free_no_decay_normalized_peak_outlives_raw_concentration():
    from tools.probes.physiology_equilibrium import no_decay_fixture
    r=no_decay_fixture();rows=r['samples']
    assert r['analytic_full_peak_duration_ms']==pytest.approx(13815.510557964274)
    for row in rows:
        expect=math.exp(-row['time_ms']/1000.)
        assert row['raw_peak']==pytest.approx(expect,rel=1e-12)
        assert row['normalized_peak']==pytest.approx(min(1.,expect/1e-6),rel=1e-12)
    assert rows[3]['raw_peak']<.00005 and rows[3]['normalized_peak']==1.

def test_scaled_eigenvalues_remain_finite_for_disparate_positive_taus():
    p=PhysiologyConfig(vlpo_tau_ms=1e-200,ox_tau_ms=1.)
    result=_equilibrium(p,ChemistryCfg(),.6,0.)
    assert result['status']=='UNIQUE_LOCALLY_STABLE_EQUILIBRIUM'
    assert all(math.isfinite(v) and v<0 for v in result['jacobian_eigenvalues_per_ms'])
    assert abs(result['jacobian_eigenvalues_per_ms'][1])<1.1

def test_ratio_handles_extreme_product_without_false_zero_certificate():
    from tools.probes.physiology_equilibrium import _positive_ratio
    assert _positive_ratio((1e200,1e200),(1e200,1e200))==pytest.approx(1.)
    assert _positive_ratio((1e-300,),(1e300,)) is None

def test_steep_pressure_threshold_roundoff_does_not_report_spurious_crossing():
    p=PhysiologyConfig(vlpo_pressure_gain=1e308)
    e=load_envelope(p,ChemistryCfg(),0.)
    assert e['stationary_sleep_trigger_load'] is None
    assert e['stationary_sleep_threshold_status']=='NUMERICAL_UNRESOLVED'
