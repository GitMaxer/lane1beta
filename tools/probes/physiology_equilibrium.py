"""Read-only algebraic diagnostic of the reduced V20 physiology, not a live controller.

Fixed effective load and fixed drive are a diagnostic assumption, not the
closed-loop organism. No native weights, configuration, state, or clocks are
modified. The optional CLI simulation creates a separate physiology fixture.
"""
from __future__ import annotations

import argparse
import json
import math


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    t = math.exp(x)
    return t / (1.0 + t)


def _logit(v):
    return math.log(v) - math.log1p(-v)


def switch_uniqueness_bound(b, c, q):
    """Maximum bcq*v*(1-v)*exp(-c*v), 0<=v<=1. <1 certifies uniqueness.

    This is a fixed-point derivative bound, not a global contraction bound for
    the two-dimensional dynamics. At an equilibrium J has negative trace and
    positive determinant under this strict condition.
    """
    b, c, q = map(float, (b, c, q))
    if any(not math.isfinite(x) or x < 0 for x in (b, c, q)) or q > 1:
        raise ValueError('finite nonnegative gains and 0<=q<=1 required')
    if c == 0 or b == 0 or q == 0:
        return 0.0
    # Stable smaller root of c*v^2-(c+2)*v+1=0. Avoid adding two
    # enormous c-sized numbers; all normal configured gains are modest.
    scale = max(1.0, c)
    v = (2.0 / scale) / (c / scale + 2.0 / scale + math.hypot(c / scale, 2.0 / scale))
    # Multiply c*v before b, so bc overflow doesn't invalidate a finite bound.
    return b * ((c * v) * q * (1.0 - v) * math.exp(-c * v))


def _orexin_source(p, drive):
    drive = float(drive)
    if not math.isfinite(drive) or drive < 0:
        raise ValueError('finite nonnegative drive required')
    return min(1.0, p.ox_baseline + p.ox_drive_gain * min(1.0, drive))


def _equilibrium(p, c, pressure, drive):
    q = _orexin_source(p, drive)
    bound = switch_uniqueness_bound(p.vlpo_ox_inhibition, p.ox_vlpo_inhibition, q)
    if not 0 <= pressure <= 1:
        raise ValueError('pressure must be in [0,1]')
    if not math.isfinite(bound) or bound >= 1.0 - 64.0 * math.ulp(1.0):
        return {'status': 'UNIQUENESS_NOT_CERTIFIED', 'bound': bound if math.isfinite(bound) else None}
    a, b, d = p.vlpo_pressure_gain, p.vlpo_ox_inhibition, p.ox_vlpo_inhibition
    def g(v):
        return _sigmoid(a*(pressure-c.sleep_threshold) - b*q*math.exp(-d*v)) - v
    lo, hi = 0., 1.
    for _ in range(96):
        mid = (lo + hi) / 2
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    v = (lo + hi) / 2
    ox = q * math.exp(-d*v)
    if q * (math.exp(-d*lo)-math.exp(-d*hi)) > 1e-12 or abs(g(v)) > 1e-12:
        return {'status':'NUMERICAL_UNRESOLVED','bound':bound}
    t = d*v
    feedback = b * ((t*q*(1-v))*math.exp(-t))
    # Scale the eigenvalue calculation to avoid overflow in squared rates;
    # compute the slow pole from the determinant to avoid cancellation.
    r, s = 1/p.vlpo_tau_ms, 1/p.ox_tau_ms
    large,small=max(r,s),min(r,s)
    if not math.isfinite(large) or small<=0 or not 0<=feedback<1:
        return {'status':'NUMERICAL_UNRESOLVED','bound':bound}
    ratio=small/large
    h=(1+ratio+math.sqrt((1-ratio)**2+4*ratio*feedback))/2
    fast=-large*h;slow=-small*(1-feedback)/h
    if not math.isfinite(fast) or not math.isfinite(slow) or not fast<0 or not slow<0:
        return {'status':'NUMERICAL_UNRESOLVED','bound':bound}
    return {'status':'UNIQUE_LOCALLY_STABLE_EQUILIBRIUM','bound':bound,'vlpo':v,'ox':ox,
            'local_feedback':feedback,'jacobian_eigenvalues_per_ms':[fast,slow],
            'equilibrium_residual':abs(g(v))}


def _positive_ratio(numerators,denominators):
    """Finite representable ratio or None, using logs to avoid product overflow."""
    if any(not math.isfinite(v) or v<=0 for v in (*numerators,*denominators)):
        return None
    log_ratio=math.fsum([*(math.log(v) for v in numerators),*(-math.log(v) for v in denominators)])
    try: result=math.exp(log_ratio)
    except OverflowError:return None
    return result if math.isfinite(result) and result>0 else None


def _load_for_pressure(p, target):
    if p.ado_production_per_ms <= 0 or not 0 <= target < 1:
        return None
    if target==0:return 0.
    return _positive_ratio((target,), (1-target,p.ado_production_per_ms,p.ado_clearance_tau_ms))


def load_envelope(p, c, drive=0.):
    """Stationary load envelope for uniform *effective* load (not raw spikes)."""
    q = _orexin_source(p, drive)
    b, d = p.vlpo_ox_inhibition, p.ox_vlpo_inhibition
    bound = switch_uniqueness_bound(b,d,q)
    gate = _load_for_pressure(p,c.sleep_threshold)
    wake_limit = _positive_ratio((p.sleep_recovery_multiplier,1-p.atp_wake_threshold),
                            (p.atp_recovery_tau_ms,p.atp_wake_threshold,p.atp_burn_per_ms))
    energy_limit = _positive_ratio((1-c.theta_energy,),
                            (p.atp_recovery_tau_ms,c.theta_energy,p.atp_burn_per_ms))
    sleep_pressure_req = None
    reason = 'UNIQUENESS_NOT_CERTIFIED'
    if bound < 1.0 - 64.0 * math.ulp(1.0):
        reason = 'UNREACHABLE_OR_ZERO_GAIN'
        if p.vlpo_pressure_gain > 0:
            if d > 0:
                vreq = max(p.vlpo_sleep_threshold,(math.log(q)-math.log(c.ox_collapse))/d) if q > 0 else p.vlpo_sleep_threshold
            else:
                vreq = p.vlpo_sleep_threshold if q <= c.ox_collapse else 1.
            if 0 < vreq < 1:
                req = max(c.sleep_threshold,c.sleep_threshold+(_logit(vreq)+b*q*math.exp(-d*vreq))/p.vlpo_pressure_gain)
                if req <= 1:
                    # Formula gives a real-valued threshold; finite precision
                    # can round it to a pressure that misses the gate when the
                    # gain is extreme. Check the equilibrium at this value.
                    result = _equilibrium(p,c,req,drive)
                    if ('vlpo' in result and result['vlpo'] >= vreq-1e-8
                            and result['ox'] <= c.ox_collapse+1e-8):
                        sleep_pressure_req = req
                        reason = 'STATIONARY_THRESHOLD_ESTIMATE_UNIQUE'
                    else:
                        reason = 'NUMERICAL_UNRESOLVED'
    sleep_load = _load_for_pressure(p,sleep_pressure_req) if sleep_pressure_req is not None else None
    return {'assumption':'stationary homogeneous effective load, constant drive; not a closed-loop/G3 claim',
            'drive':drive,'orexin_source':q,'switch_uniqueness_bound':bound if math.isfinite(bound) else None,
            'awake_global_pressure_gate_load':gate,'awake_global_atp_gate_load':energy_limit,
            'stationary_sleep_trigger_pressure':sleep_pressure_req,'stationary_sleep_trigger_load':sleep_load,
            'stationary_sleep_threshold_status':reason,
            'sleep_constant_load_atp_recovery_limit':wake_limit}


def stationary_state(p,c,load,drive=0.):
    load=float(load)
    if not math.isfinite(load) or load<0:raise ValueError('finite nonnegative effective load required')
    awake_recovery=1/p.atp_recovery_tau_ms
    asleep_recovery=p.sleep_recovery_multiplier*awake_recovery
    clear=1/p.ado_clearance_tau_ms;prod=p.ado_production_per_ms*load
    burn=p.atp_burn_per_ms*load
    if not all(math.isfinite(x) and x>0 for x in (awake_recovery,asleep_recovery,clear,awake_recovery+burn,asleep_recovery+burn,prod+clear)):
        raise ValueError('stationary rates not representable in FP64')
    atp=awake_recovery/(awake_recovery+burn)
    ado=prod/(prod+clear)
    eq=_equilibrium(p,c,ado,drive)
    return {'effective_load':load,'awake_atp_star':atp,'awake_pressure_star':ado,
            'asleep_atp_star':asleep_recovery/(asleep_recovery+burn),
            'awake_pressure_or_energy_gate_closed':ado>=c.sleep_threshold or atp<=c.theta_energy,
            'stationary_switch':eq,
            'awake_sleep_transition_eligible':(ado>=c.sleep_threshold and eq['vlpo']>=p.vlpo_sleep_threshold and eq['ox']<=c.ox_collapse)
                if 'vlpo' in eq else None}


def simulate_fixture(load, drive, duration_ms=60000., sample_ms=100.):
    """Run actual reduced physiology on a new one-zone fixture, held load."""
    import torch
    from ziwago.organism.physiology import OrganismPhysiology
    if not math.isfinite(duration_ms) or not 0<duration_ms<=120000 or not math.isfinite(sample_ms) or not 0<sample_ms<=1000:
        raise ValueError('bounded positive duration/sample required')
    phy=OrganismPhysiology(1);x=torch.tensor([load],dtype=torch.float64)
    t=0.;closed=0
    while t<duration_ms:
        dt=min(sample_ms,duration_ms-t)
        state=phy.advance(x,drive=drive,dt_ms=dt)
        closed += int(state['f_mod']==0.)
        t+=dt
    return {'held_load':load,'drive':drive,'duration_ms':duration_ms,'sample_ms':sample_ms,
            'final_phase':phy.phase,'pressure':phy.process_s,'atp':float(phy.zone_atp[0]),
            'vlpo':phy.vlpo,'ox':phy.s.ox,'f_mod':phy.f_mod(),'sampled_zero_gate_count':closed,
            'phase_events':phy.phase_events}


def no_decay_fixture(*, initial_peak=1., tau_ms=1000., sample_times=(0.,1000.,5000.,10000.,14000.,20000.)):
    """Examine current max-normalized NO signal after a held source is removed."""
    import torch
    from ziwago.chemistry.volume import VolumeTransmission
    peak,tau=float(initial_peak),float(tau_ms)
    if not math.isfinite(peak) or peak<=0 or not math.isfinite(tau) or tau<=0:
        raise ValueError('finite positive peak and tau required')
    times=list(map(float,sample_times))
    if not times or any(not math.isfinite(t) or t<0 for t in times) or times!=sorted(set(times)):
        raise ValueError('ordered unique nonnegative times required')
    field=VolumeTransmission(3,no_tau=tau,radius=1)
    # Use double for the fixture; no real source state is modified.
    field.no=torch.tensor([.5*peak,peak,.25*peak],dtype=torch.float64)
    zero=torch.zeros(3,dtype=torch.float64);last=0.;rows=[]
    for t in times:
        field.step(zero,zero,dt_ms=t-last);last=t
        rows.append({'time_ms':t,'raw_peak':float(field.no.max()),'normalized_peak':float(field.ltp_field().max())})
    return {'scope':'source-free VolumeTransmission fixture, not a measured native trajectory',
            'tau_ms':tau,'initial_peak':peak,'peak_normalization_floor':1e-6,
            'analytic_full_peak_duration_ms':max(0.,tau*(math.log(peak)-math.log(1e-6))), 'samples':rows}


def main():
    from ziwago.organism.physiology import PhysiologyConfig
    from ziwago.config import ChemistryCfg
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--simulate',action='store_true');args=ap.parse_args()
    p,c=PhysiologyConfig(),ChemistryCfg()
    report={'scope':'reduced physiology only; no G3/checkpoint/run','load_envelopes':[load_envelope(p,c,d) for d in (0.,.5,1.)],
            'stationary':[stationary_state(p,c,l,0.) for l in (.5,.7,.8,1.)]}
    if args.simulate:
        report['natural_fixture']=[simulate_fixture(l,0.) for l in (.5,.7,.8,1.)]
        report['no_decay_fixture']=no_decay_fixture()
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
