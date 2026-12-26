"""Read-only delayed metabolic accounting for a fixed native physiology model.

ATP is a model fraction, not a physical number of ATP molecules or joules.
A gross burn is not the net depletion: recovery occurs simultaneously.
Only constant-phase held-load intervals with actual before/after state and
adjacent source receipts are eligible. No simulated clock is advanced here.
"""
from __future__ import annotations

import math
import numpy as np
import torch


def _vector(value, name, n=None):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().double().numpy()
    v = np.asarray(value, dtype=np.float64)
    if v.ndim != 1 or not v.size or n is not None and len(v) != n or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError(f'invalid {name} vector')
    return v


def atp_interval_flux(atp0, load, *, dt_ms, recovery_per_ms, burn_per_load_ms):
    """Integrate A'=r(1−A)−bLA exactly for constant r,L.

    Return positive gross recovery/source, gross use/sink and endpoint.
    Evaluation avoids subtracting two nearly equal duration averages at small q.
    It is intentionally bounded to realistic finite diagnostic intervals.
    """
    a = _vector(atp0,'initial ATP'); L = _vector(load,'effective load',len(a))
    dt,r,b = map(float,(dt_ms,recovery_per_ms,burn_per_load_ms))
    if (np.any(a > 1) or not all(math.isfinite(x) for x in (dt,r,b)) or not 0 < dt <= 1e3 or r <= 0 or b < 0):
        raise ValueError('invalid fixed-phase ATP model')
    beta=b*L; rate=r+beta; q=rate*dt
    if not np.isfinite(q).all() or np.any(q <= 0) or np.any(q > 1e3):
        raise ValueError('ATP model outside diagnostic numeric corridor')
    # phi = integral exp(-rate*t) dt, psi = integral (1-exp(-rate*t)) dt.
    phi=dt*(-np.expm1(-q)/q)
    small=q<1e-4; psi=dt-phi
    u=q[small];psi[small]=dt*u*(.5+u*(-1/6+u*(1/24+u*(-1/120+u/720))))
    equilibrium=r/rate
    int_a=a*phi+equilibrium*psi
    missing=(1-a)*phi+(beta/rate)*psi
    consumed=beta*int_a; replenished=r*missing
    end=a+replenished-consumed
    if not all(np.isfinite(v).all() for v in (consumed,replenished,end)):
        raise ValueError('nonfinite ATP flux')
    return consumed,replenished,end


def audit_delivery_cost(observations, *, recovery_tau_ms, burn_per_load_ms, sleep_recovery_multiplier):
    """Quantify model ATP burn from the *previous* physical source tick's load.

    Caller must capture full-precision ATP before/after each actual integrated
    tick, phase-event list lengths, native ZoneEventFrame and copied last_tick.
    This is no-op attribution bookkeeping; not a causal/neural performance claim.
    """
    tau,b,m=map(float,(recovery_tau_ms,burn_per_load_ms,sleep_recovery_multiplier))
    if not all(math.isfinite(v) for v in (tau,b,m)) or tau<=0 or b<0 or m<=0:
        raise ValueError('invalid fixed physiology configuration')
    rows=[]; previous=None; sums=None
    for obs in observations:
        frame=obs['frame']; t=obs['telemetry']; tick=getattr(frame,'tick_id',None)
        if (type(tick) is not int or tick<1 or type(t['tick']) is not int or tick!=t['tick']
                or t['load_applied_at_tick']!=tick or t['load_observed_at_tick']!=tick
                or type(t['load_applied_source_tick']) is not int or t['load_applied_source_tick']!=tick-1):
            raise ValueError('missing exact previous physical load receipt')
        if obs['phase_before']!=t['phase'] or obs['phase_events_before']!=obs['phase_events_after']:
            raise ValueError('phase transition interval requires a segmented flux trace')
        if t['phase'] not in ('awake','nrem','rem'):
            raise ValueError('unrecognized physical phase')
        a0=_vector(obs['atp_before'],'ATP before'); n=len(a0)
        a1=_vector(obs['atp_after'],'ATP after',n)
        applied=_vector(t['load_applied'],'applied load',n); observed=_vector(t['load_observed'],'observed load',n)
        effective=_vector(t['effective_load_applied'],'effective load',n)
        if np.any(a1>1) or np.any(effective<applied):raise ValueError('invalid physical load or ATP')
        dt=float(t['time_ms'])-float(obs['time_before_ms'])
        snapshot=frame.chemistry
        if (snapshot is None or snapshot.tick_id!=tick or snapshot.phase!=t['phase']
                or tuple(snapshot.zone_state.shape)!=(n,3)):
            raise ValueError('missing physical chemistry frame')
        zone=snapshot.zone_state.detach().cpu().numpy()
        # Mesh consumes a float32 projection of full-precision physical state.
        if not np.array_equal(zone[:,0],a1.astype(zone.dtype)) or not np.array_equal(zone[:,2],applied.astype(zone.dtype)):
            raise ValueError('mesh chemistry differs from stated full-precision physical receipt')
        final=frame.mesh_final_source.detach().cpu().numpy();raw=frame.mesh_winner_zones.detach().cpu().numpy()
        if (final.shape!=raw.shape or final.ndim!=2 or final.dtype.kind not in 'iu' or raw.dtype.kind not in 'iu'
                or np.any((final<-2)|(final>=n)) or np.any((raw<-1)|(raw>=n)) or np.any((final>=0)&(raw!=final))):
            raise ValueError('invalid final source attribution')
        own_fresh=np.bincount(final[final>=0],minlength=n)
        used,recovered,pred=atp_interval_flux(a0,effective,dt_ms=dt,recovery_per_ms=(m if t['phase']!='awake' else 1.)/tau,burn_per_load_ms=b)
        residual=float(np.max(np.abs(pred-a1)))
        if residual>5e-12:raise ValueError('fixed-phase model conservation mismatch')
        if sums is None:sums=np.zeros((n,4),dtype=np.float64)
        if previous is not None:
            if tick!=previous['tick']+1 or not np.array_equal(applied,previous['observed']) or not np.array_equal(a0,previous['atp_after']) or float(obs['time_before_ms'])!=previous['time_after']:
                raise ValueError('noncontiguous or inconsistent measured physical load/state chain')
            sums[:,0]+=used;sums[:,1]+=recovered;sums[:,2]+=previous['fresh'];sums[:,3]+=effective*dt
            linked=True
        else:linked=False
        rows.append(dict(tick=tick,load_source_tick=tick-1,linked_prior_frame=linked,model_burn=used.tolist(),model_recovery=recovered.tolist(),actual_net=(a1-a0).tolist(),residual=residual,current_fresh=own_fresh.tolist()))
        if len(rows)>4096:raise ValueError('bounded ledger limit exceeded')
        previous=dict(tick=tick,observed=observed,atp_after=a1,fresh=own_fresh,time_after=float(t['time_ms']))
    if not rows:raise ValueError('no measured intervals')
    zones=[dict(zone=i,matched_model_burn=float(use),matched_model_recovery=float(recovery),prior_fresh_deliveries=int(fresh),integrated_effective_load=float(load),gross_burn_per_prior_fresh=float(use/fresh) if fresh else None) for i,(use,recovery,fresh,load) in enumerate(sums)]
    return dict(schema='metabolic_delivery_ledger.v1',intervals=len(rows),linked_intervals=len(rows)-1,max_endpoint_residual=max(x['residual'] for x in rows),zones=zones,rows=rows,first_interval_unattributed=True,last_delivery_cost_unobserved=True,units='normalized model ATP fraction; not joules',causal_effect_proven=False)
