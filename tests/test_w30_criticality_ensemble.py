"""Wave30 synthetic CPU diagnostic contracts, no native regulator writes."""
import numpy as np
import pytest
from tools.probes.criticality_ensemble_mr import (
    ensemble_reverberation, synthetic_branching, delayed_relay_linearization,
)


def estimate(a, **kwargs):
    n,T=a.shape
    t=np.broadcast_to(np.arange(T),a.shape).copy()
    e=np.ones_like(a,dtype=bool)
    opts=dict(trial_ids=[f"t{i}" for i in range(n)],
              independent_realizations_declared=True,same_condition_declared=True)
    t=kwargs.pop("ticks",t);e=kwargs.pop("exposed",e)
    opts.update(kwargs)
    return ensemble_reverberation(a,t,e,**opts)


@pytest.mark.parametrize("m",[.70,.85,.95])
@pytest.mark.parametrize("p",[1.,.2])
def test_known_nonstationary_branching_recovered(m,p):
    a=synthetic_branching(20261227,m,p=p)
    r=estimate(a)
    assert r.ready, r.reason
    assert abs(r.estimate-m)<.025
    assert r.origin_count==a.shape[1]-16
    assert abs(r.signed_lag_slopes[0]-r.uncorrected_slopes[0])>.01


def test_reject_deterministic_replay_and_unverified_provenance():
    a=synthetic_branching(17,.85)
    assert estimate(a,independent_realizations_declared=False).reason=="independence_not_declared"
    assert estimate(a,same_condition_declared=False).reason=="same_condition_not_declared"
    repeated=np.tile(a[0],(32,1))
    assert estimate(repeated).reason=="identical_trace_pseudoreplication_risk"


def test_reject_unexposed_and_clock_gaps():
    a=synthetic_branching(19,.85,trials=32,ticks=128)
    e=np.ones_like(a,dtype=bool);e[2,17]=False
    assert estimate(a,exposed=e).reason=="incomplete_exposure"
    t=np.broadcast_to(np.arange(128),a.shape).copy()
    t[3,100:]+=1
    assert estimate(a,ticks=t).reason=="nonuniform_or_missing_tick"


def test_delay_changes_local_stability_even_with_identical_gain():
    instant=delayed_relay_linearization(20.,[1.])
    delayed=delayed_relay_linearization(20.,[0.,0.,0.,0.,1.])
    assert instant["spectral_radius"]==pytest.approx(.1)
    assert instant["local_linear_stable"]
    assert delayed["spectral_radius"]>1.
    assert not delayed["local_linear_stable"]
    assert not delayed["native_stability_claimed"]


@pytest.mark.parametrize("d",[0,1,16,64])
def test_delay_independent_sufficient_bound_for_small_sensitivity(d):
    q=np.zeros(d+1);q[-1]=1.
    r=delayed_relay_linearization(1.,q,horizon=4)
    assert r["delay_independent_strict_contraction_bound"]==pytest.approx(.95)
    assert r["delay_independent_sufficient"] and r["local_linear_stable"]


def test_exact_current_native_single_trial_estimator_confounded():
    from tools.probes.criticality_ensemble_mr import compare_current_native_monitor
    a=synthetic_branching(20261227,.70)
    native=compare_current_native_monitor(a)
    corrected=estimate(a)
    assert native["ready_trials"]==len(a)
    assert native["median"]>.94
    assert corrected.ready and abs(corrected.estimate-.70)<.025
