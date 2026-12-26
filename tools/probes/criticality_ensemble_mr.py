"""Wave30 offline ensemble MR and delayed-control diagnostics (NumPy CPU).

No organism imports, actuator writes, new native learning or causal inference.
The signed residual estimator is motivated by de Heuvel et al.,
Phys. Rev. E 102, 040301 (2020), doi:10.1103/PhysRevE.102.040301.
Fixed origins across lags give one population amplitude under independent,
constant binomial thinning and a common time-varying input.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import argparse
import json
import math
import numpy as np


@dataclass(frozen=True)
class EnsembleMRResult:
    ready: bool
    reason: str
    trials: int
    ticks_per_trial: int
    origin_count: int
    signed_lag_slopes: tuple
    uncorrected_slopes: tuple
    estimate: float | None = None
    amplitude: float | None = None
    fit_r2: float | None = None
    tau_ms: float | None = None
    provenance: str = "offline_observational_same_condition_ensemble_not_causal"


def _fit(slopes, min_r2):
    k = np.arange(1, len(slopes)+1, dtype=np.float64)
    slopes = np.asarray(slopes, dtype=np.float64)
    # Reject meaningfully contradictory initial signed lags, don't take
    # their absolute value or silently remove negative values from fits.
    if slopes[0] <= 0 or slopes[1] <= 0 or slopes[2] <= 0:
        return None, None, None, "nonpositive_initial_lags"
    candidates = np.linspace(.001, .999, 999)
    basis = candidates[:, None] ** k[None, :]
    amp = (basis @ slopes) / np.sum(basis*basis, axis=1)
    errs = np.sum((basis*amp[:, None]-slopes)**2, axis=1)
    errs[amp <= 0] = np.inf
    idx = int(np.argmin(errs))
    total = np.sum((slopes-slopes.mean())**2)
    if not np.isfinite(errs[idx]) or total <= 1e-20:
        return None, None, None, "degenerate_fit"
    score = 1-float(errs[idx]/total)
    if candidates[idx] >= .998:
        return None, None, score, "boundary_fit"
    if score < min_r2:
        return None, None, score, "poor_signed_lag_fit"
    return float(candidates[idx]), float(amp[idx]), score, "ensemble_signed_lag_fit"


def ensemble_reverberation(activity, ticks, exposed, *, trial_ids,
                           independent_realizations_declared=False,
                           same_condition_declared=False,
                           dt_ms=1., max_lag=16, min_trials=16,
                           min_origins=64, min_r2=.85):
    """Estimate a shared AR(1) decay from equal-phase independent trials.

    a[i,t] is nonnegative activity, with true per-trial physical ticks (no
    padding or zero imputation), and equal-phase samples t across trials.
    The two declarations are provenance assertions, NOT established by the
    code; report them only if separately validated. Repeated deterministic
    rollback/replay on the same RNG stream is not independent replication.
    """
    if (type(max_lag) is not int or max_lag < 3 or
            type(min_trials) is not int or min_trials < 4 or
            type(min_origins) is not int or min_origins < 16 or
            not math.isfinite(dt_ms) or dt_ms <= 0 or
            not math.isfinite(min_r2) or not 0 <= min_r2 <= 1):
        raise ValueError("invalid ensemble MR configuration")
    a=np.asarray(activity,dtype=np.float64)
    t=np.asarray(ticks)
    e=np.asarray(exposed)
    if (a.ndim!=2 or t.shape!=a.shape or e.shape!=a.shape or
            t.dtype.kind not in 'iu' or e.dtype.kind!='b' or
            not np.isfinite(a).all() or np.any(a<0)):
        raise ValueError("need finite nonnegative trial-by-tick activity, integral ticks and boolean exposure")
    n,T=a.shape
    if n*T>16_777_216:
        raise ValueError("bounded diagnostic; use predeclared windows")
    if len(trial_ids)!=n or any(not isinstance(i,str) or not i for i in trial_ids) or len(set(trial_ids))!=n:
        raise ValueError("unique trial IDs required")
    origins=max(0,T-max_lag)
    def no(reason, slopes=(), raw=(), score=None):
        return EnsembleMRResult(False,reason,n,T,origins,tuple(slopes),tuple(raw),fit_r2=score)
    if independent_realizations_declared is not True:
        return no("independence_not_declared")
    if same_condition_declared is not True:
        return no("same_condition_not_declared")
    if n<min_trials or origins<min_origins:
        return no("insufficient_trials_or_ticks")
    if not e.all(): return no("incomplete_exposure")
    if np.any(t<0) or not np.all(t[:,1:]>t[:,:-1]) or not np.all(np.diff(t,axis=1)==1):
        return no("nonuniform_or_missing_tick")
    # Identical entire traces cannot provide independent evidence in our
    # reproducible simulator. This conservative guard can reject legitimate
    # low-entropy independent data; it is not an independence test.
    if len(np.unique(a,axis=0))!=n: return no("identical_trace_pseudoreplication_risk")
    x=a-a.mean(axis=0,keepdims=True)
    u=x[:,:origins]
    den=float(np.sum(u*u))
    # Every lag uses exactly the same origin set t=0,...,T-1-max_lag.
    if not math.isfinite(den) or den <= 1e-12: return no("zero_or_invalid_residual_variance")
    r=np.array([np.sum(u*x[:,k:k+origins])/den for k in range(1,max_lag+1)])
    ar=a-a.mean()
    ur=ar[:,:origins]
    dr=float(np.sum(ur*ur))
    rn=np.array([np.sum(ur*ar[:,k:k+origins])/dr for k in range(1,max_lag+1)])
    if not np.isfinite(r).all() or not np.isfinite(rn).all():
        return no("nonfinite_lag_slopes")
    m,b,score,reason=_fit(r,min_r2)
    if m is None: return no(reason,r.tolist(),rn.tolist(),score)
    return EnsembleMRResult(True,reason,n,T,origins,tuple(r.tolist()),
                            tuple(rn.tolist()),m,b,score,-dt_ms/math.log(m))


def delayed_relay_linearization(beta, delay_weights, *, gain_rate=.5,
                                retain=.9, equilibrium_gain=1., horizon=32):
    """Numerical local gain-pole diagnostic; no native stability guarantee.

    Model: m_hat[t]-target ≈ beta * Σ_j q[j] δg[t-j].
    Linearized update: δg[t+1] = retain*δg[t] -
      (1-retain)*gain_rate*equilibrium_gain*beta*Σ_j q[j]δg[t-j].
    q is a declared nonnegative FIR approximation, not the nonlinear native MR.
    Delay-lag state norm here is unweighted Euclidean in gain coordinates.
    """
    q=np.asarray(delay_weights,dtype=np.float64)
    if (q.ndim!=1 or not 1<=len(q)<=65 or not np.isfinite(q).all() or
            np.any(q<0) or not math.isclose(float(q.sum()),1.,abs_tol=1e-12) or
            any(not math.isfinite(v) for v in (beta,gain_rate,retain,equilibrium_gain)) or
            gain_rate<0 or not 0<=retain<1 or equilibrium_gain<=0 or
            type(horizon) is not int or not 1<=horizon<=256):
        raise ValueError("invalid local model")
    c=(1-retain)*gain_rate*equilibrium_gain*beta
    first=-c*q
    first[0]+=retain
    A=np.zeros((len(q),len(q)),dtype=np.float64)
    A[0]=first
    A[1:,:-1]=np.eye(len(q)-1)
    eig=np.linalg.eigvals(A)
    rho=float(np.max(np.abs(eig)))
    P=np.eye(len(q))
    norms=[]
    for h in range(1,horizon+1):
        P=A@P
        norm=float(np.linalg.norm(P,ord=2))
        if not math.isfinite(norm): raise ValueError("nonfinite matrix power")
        norms.append(norm)
    # Sufficient uniform-in-delay bound in the infinity history norm;
    # if r+c_abs<1, the max history magnitude shrinks over d+1 steps.
    robust=float(retain+abs(c))
    return {"spectral_radius":rho, "local_linear_stable":rho<1,
            "peak_history_l2_gain":max(norms), "peak_horizon":int(np.argmax(norms)+1),
            "horizon":horizon, "l2_gain_by_horizon":norms,
            "delay_independent_strict_contraction_bound":robust,
            "delay_independent_sufficient":robust<1.,
            "declared_beta":float(beta), "declared_delay_weights":q.tolist(),
            "native_stability_claimed":False}


def synthetic_branching(seed, m, *, trials=128, ticks=1024, p=.2):
    """Known Poisson branching with deterministic changing immigration and
    independent binomial observations. Synthetic validation only."""
    rng=np.random.default_rng(seed)
    tt=np.arange(ticks)
    h=np.where((tt//64)%2==0,20.,80.)
    full=np.empty((trials,ticks),dtype=np.int64)
    full[:,0]=rng.poisson(h[0]/(1-m),size=trials)
    for t in range(1,ticks):
        full[:,t]=rng.poisson(m*full[:,t-1]+h[t-1])
    return rng.binomial(full,p)


def compare_current_native_monitor(activity):
    """Explicit optional benchmark of current source, not native control."""
    from collections import deque
    from ziwago.core.criticality import CriticalityMonitor
    mon=CriticalityMonitor(window_size=512)
    values=[mon._mr_estimate(deque(row[-512:])) for row in activity]
    measured=np.array([v for v in values if v is not None])
    return {"ready_trials":int(measured.size),"trials":len(values),
            "median":float(np.median(measured)) if measured.size else None,
            "q05_q95":np.quantile(measured,[.05,.95]).tolist() if measured.size else None}


def run_demo(*, compare_native=False):
    rows=[]
    for m in (.70,.85,.95):
        for p in (1.,.2):
            a=synthetic_branching(20261227,m,p=p)
            t=np.broadcast_to(np.arange(a.shape[1]),a.shape)
            r=ensemble_reverberation(a,t,np.ones_like(a,dtype=bool),
                trial_ids=[f"independent-{i}" for i in range(len(a))],
                independent_realizations_declared=True,same_condition_declared=True)
            estimate_uncorrected=_fit(r.uncorrected_slopes,.85)
            row={"synthetic_true_m":m,"observation_probability":p,
                 "corrected":asdict(r),"uncorrected_fit":estimate_uncorrected}
            if compare_native:
                row["actual_source_single_trial_MR"]=compare_current_native_monitor(a)
            rows.append(row)
    r0=delayed_relay_linearization(20., [1.])
    r4=delayed_relay_linearization(20., [0.,0.,0.,0.,1.])
    return {"cases":rows,"same_beta_no_delay":r0,"same_beta_four_steps_delay":r4,
            "native_claim":False}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-native", action="store_true",
                        help="also use exact current source's single-trial MR estimator")
    print(json.dumps(run_demo(compare_native=parser.parse_args().compare_native),
                     indent=2,allow_nan=False))
