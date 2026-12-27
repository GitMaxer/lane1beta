"""Finite observed and declared-ball robust pair-margin bounds on native reads.

An empirical radius from measured physical interventions is not a bound on
all future responses. All witnesses are offline and finally materialized in a
disposable exact-prefix native owner; no learning/slot release is performed.
"""
from __future__ import annotations

import argparse
import json
import math
import itertools

import numpy as np
import torch

from tools.probes.nightlab_round05_native_response import fixture,_mesh_receipt
from tools.probes.nightlab_round07_prefix_response import _capture_free,_row
from tools.probes.nightlab_round13_native_strata import prefix_anchor,redistribute,state_hash
from tools.probes.mesh_delivery_audit import audit_mesh_delivery
from ziwago.organism.trainer_handoff import data_sha256

PAIR=(7,9)                   # predeclared artificial contrast, not semantic labels
MARGINS=(.02,.1)
RADII=(.05,.25)
CAP=1.000002                # allows only ordinary FP32 unit-column rounding
H=1/32
CALIBRATION=((H,0,0,0),(-H,0,0,0),(0,H,0,0),(0,-H,0,0))
RESERVED=((H/4,H/4,0,0),(-H/4,H/4,0,0),(H*4,-H*4,0,0))
ZERO=(0.,0.,0.,0.)


def norm(x):return float(np.linalg.norm(x))


def support_upper(u,eps,v0,radius,cap,lam):
    """Necessary upper bound for common pair margin under declared L2 balls.

    Assumptions: only two final columns move, ||Delta W||_F <= R, each
    final column norm <= cap; observed centers/signs x_i*s_i and radii eps_i.
    eps=0 for finite captured constraints. Every simplex vector is a valid
    upper witness independent of any optimizer convergence.
    """
    u=np.asarray(u,dtype=np.float64);eps=np.asarray(eps,dtype=np.float64)
    v0=np.asarray(v0,dtype=np.float64);lam=np.asarray(lam,dtype=np.float64)
    if (u.ndim!=2 or len(u)<1 or v0.shape!=(u.shape[1],) or eps.shape!=(len(u),)
            or lam.shape!=(len(u),) or not all(np.isfinite(a).all() for a in (u,eps,v0,lam))
            or np.any(eps<0) or np.any(lam<0) or not np.isclose(lam.sum(),1.,atol=1e-12,rtol=0.)
            or not math.isfinite(radius) or radius<0 or not math.isfinite(cap) or cap<=0):
        raise ValueError('invalid robust pair support geometry')
    lam=lam/lam.sum();mu=lam@u;ebar=float(lam@eps);b=math.sqrt(2.)*radius
    lo=max(0.,norm(v0)-b);hi=min(2*cap,norm(v0)+b)
    if lo>hi+1e-12:raise ValueError('empty relaxed difference-radius set')
    # For every permitted v, m <= mu dot v - ebar ||v||.
    # Decompose v=v0+d; ||d||<=sqrt(2)R. Independently use total
    # column-ball radius and lower/upper norm constraints; take tightest.
    q=norm(mu)-ebar
    bounds=dict(radius_affine=float(mu@v0)+b*norm(mu)-ebar*lo,
                cap_affine=2*cap*norm(mu)-ebar*lo,
                direction_norm=q*(hi if q>=0 else lo))
    raw=min(bounds.values())
    # Conservative numerical guard for this bounded actual FP64 calculation;
    # not a certified interval-arithmetic implementation.
    guard=1e-10*max(1.,abs(raw),norm(v0),norm(mu),ebar,b,cap)
    return dict(raw_upper_bound=raw,upper_bound=raw+guard,bounds=bounds,
                numerical_guard=guard,mu_norm=norm(mu),weighted_epsilon=ebar,
                difference_radius=b,difference_norm_lower=lo,difference_norm_upper=hi,
                support=[dict(index=int(i),weight=float(lam[i])) for i in np.flatnonzero(lam)],
                necessary_only=True)


def best_upper(u,eps,v0,radius,cap):
    # All singleton and 2-point simplex witnesses are admissible; minimizer
    # search is heuristic, so only returned evaluated witness is evidence.
    u=np.asarray(u,dtype=np.float64);n=len(u)
    best=None
    for i,j in itertools.combinations_with_replacement(range(n),2):
        a,b=u[i],u[j]
        d=a-b;den=float(d@d)
        lambdas=[0.,.25,.5,.75,1.]
        if den>0:lambdas.append(float(np.clip(-(b@d)/den,0.,1.)))
        for v in lambdas:
            w=np.zeros(n);w[i]+=v;w[j]+=1-v
            r=support_upper(u,eps,v0,radius,cap,w)
            if best is None or r['upper_bound']<best['upper_bound']:best=r
    return best


def robust_lower(u,eps,v):
    """Exact real-arithmetic worst margin over independent declared balls."""
    u=np.asarray(u,dtype=np.float64);eps=np.asarray(eps,dtype=np.float64)
    v=np.asarray(v,dtype=np.float64)
    return float(np.min(u@v-eps*norm(v)))


def materialize(w,y,z,centers,eps,signs,radius,cap):
    """Small deterministic native-normalized candidate search on calibration only.

    The output is actual original-dtype full projector, not an unconstrained
    difference-vector witness. Every tested step is normalized before the
    final radius/cap checks; frozen other columns are exact.
    """
    v0=(w[:,y].double()-w[:,z].double()).numpy()
    u=np.asarray(centers)*np.asarray(signs)[:,None]
    best=w.detach().clone()
    best_score=robust_lower(u,eps,v0)
    # Fixed directional grid from calibration centers, worst-margin center,
    # and signed mean. No reserved responses accepted by this function.
    dirs=[u[i] for i in range(len(u))]+[u.mean(0)]
    for d in dirs:
        dn=norm(d)
        if dn<=1e-15:continue
        d=torch.from_numpy(d/dn).to(w)
        for t in (radius/32,radius/16,radius/8,radius/4,radius/2,radius):
            trial=w.detach().clone()
            trial[:,y]=torch.nn.functional.normalize(w[:,y]+t*d,dim=0)
            trial[:,z]=torch.nn.functional.normalize(w[:,z]-t*d,dim=0)
            r=float((trial.double()-w.double()).norm())
            if r>radius or float(trial[:,[y,z]].double().norm(dim=0).max())>cap:continue
            v=(trial[:,y].double()-trial[:,z].double()).numpy()
            score=robust_lower(u,eps,v)
            if score>best_score:best_score=score;best=trial
    mutable=torch.zeros(w.shape[1],dtype=torch.bool);mutable[y]=mutable[z]=True
    assert data_sha256(best[:,~mutable])==data_sha256(w[:,~mutable])
    distance=float((best.double()-w.double()).norm())
    norms=best[:,[y,z]].double().norm(dim=0).tolist()
    assert distance<=radius and max(norms)<=cap
    assert all(abs(n-1.)<=2e-6 for n in norms)
    return best,dict(final_radius=distance,final_norms=norms,calibration_ball_lower=best_score,
                     payload_sha=data_sha256(best),frozen_columns_sha=data_sha256(best[:,~mutable]),
                     original_dtype=str(w.dtype))


def native_trial(core,prepared,anchor,prefix,coeff,projector=None):
    original=state_hash(core);pinned=data_sha256(anchor)
    with core.evaluation_context():
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        assert state_hash(core)==pinned
        try:
            mesh=core.moe_cortex.synaptic_mesh
            intervention=redistribute(mesh,coeff);before=_mesh_receipt(mesh)
            if projector is not None:
                loop=core.spiking_language_loop
                assert loop.w_projector.shape==projector.shape and loop.w_projector.dtype==projector.dtype
                loop.w_projector.copy_(projector)
                assert data_sha256(loop.w_projector)==data_sha256(projector)
            ids,logits,out,_=core._language_token_distribution(prepared['q'],list(prefix),len(prefix))
            row=_row(core,list(prefix),len(prefix),ids,logits,out)
            frames=out.zone_event_frames
            if before!=_mesh_receipt(mesh):raise RuntimeError('physical map changed unexpectedly')
            ledger=audit_mesh_delivery(frames,mesh.zone_targets,mesh.zone_connection_weights,frozen_map_declared=True)
            row['raw_source']=torch.stack([f.mesh_winner_zones.detach().clone() for f in frames])
            row['intervention']=intervention;row['ledger']=ledger
            row['end_state_sha']=state_hash(core)
        finally:
            core.load_runtime_state(anchor,remove_missing_attributes=True)
            assert state_hash(core)==pinned
    assert state_hash(core)==original
    row['restored_sha']=original;row['restored_prefix_sha']=pinned
    return row


def physical_switch(a,b):
    f,g=a['frames'],b['frames']
    if f['ticks']!=g['ticks']:raise RuntimeError('different native physical tick receipts')
    return dict(route_changed_ticks=sum(i!=j for i,j in zip(f['active'],g['active'])),
                spike_changes=int((f['spikes']!=g['spikes']).sum()),
                raw_winner_changes=int((a['raw_source']!=b['raw_source']).sum()),
                final_source_changes=int((f['final_sources']!=g['final_sources']).sum()),
                physical_equal=a['physical_sha']==b['physical_sha'])


def study(seed=19,quick=False,geometry_only=False):
    core=fixture(seed,capacitance=2.,ff_strength=.05,dwell=6)
    original=state_hash(core);w=core.spiking_language_loop.w_projector.detach().clone()
    prepared,free,free_meta=_capture_free(core)
    content=[t for t in free[0]['raw_metrics']['order'] if t!=core.eos_token_id]
    prefixes=[[content[0]],[content[1]]]
    anchors=[prefix_anchor(core,prepared,p) for p in prefixes]
    # The target columns are fixed beforehand, not chosen from desired margins.
    ids=list(core.spiking_language_loop.token_ids);y,z=map(ids.index,PAIR)
    bases=[native_trial(core,prepared,a,p,ZERO) for a,p in zip(anchors,prefixes)]
    cal=[[(v,native_trial(core,prepared,a,p,v)) for v in CALIBRATION]
         for a,p in zip(anchors,prefixes)]
    reserve_grid=RESERVED[:2] if quick else RESERVED
    reserved=[[(v,native_trial(core,prepared,a,p,v)) for v in reserve_grid]
              for a,p in zip(anchors,prefixes)]
    if not all(r['eventful'] for r in bases+[r for d in cal+reserved for _,r in d]):
        raise RuntimeError('incomplete eventful fixed contrast; no certificate')
    centers=np.stack([r['read'].double().numpy() for r in bases])
    eps=np.array([max(float((r['read'].double()-b['read'].double()).norm()) for _,r in rows)
                  for b,rows in zip(bases,cal)])
    # Exact measured finite set (incl baseline, calibration and reserve).
    allrows=[[(ZERO,b)]+c+r for b,c,r in zip(bases,cal,reserved)]
    traces=[]
    for i,(b,rows) in enumerate(zip(bases,allrows)):
        for j,(coeff,r) in enumerate(rows):
            drift=float((r['read'].double()-b['read'].double()).norm())
            traces.append(dict(prefix=prefixes[i],coeff=coeff,phase='center' if j==0 else 'calibration' if j<=len(CALIBRATION) else 'reserved',
                               drift_l2=drift,calibration_radius=float(eps[i]),inside_declared_ball=bool(drift<=eps[i]+1e-12),
                               switches=physical_switch(b,r),read_sha=data_sha256(r['read']),raw_logits=r['score'].tolist(),
                               physical_sha=r['physical_sha'],ticks=r['frames']['ticks'],
                               read_values=r['read'].double().tolist(),
                               restored_sha=r['restored_sha'],restored_prefix_sha=r['restored_prefix_sha']))
    conditions=[]
    v0=(w[:,y].double()-w[:,z].double()).numpy()
    # Both contrast labels predeclared as mathematical tasks, not language gold.
    for signspec in ((1,1),(1,-1)):
        u=centers*np.array(signspec)[:,None]
        observed=np.stack([r['read'].double().numpy()*s
                           for s,rows in zip(signspec,allrows) for _,r in rows])
        for radius in RADII:
            finite=best_upper(observed,np.zeros(len(observed)),v0,radius,CAP)
            ball=best_upper(u,eps,v0,radius,CAP)
            candidate,receipt=materialize(w,y,z,centers,eps,signspec,radius,CAP)
            v=(candidate[:,y].double()-candidate[:,z].double()).numpy()
            receipt['finite_observed_lower']=float((observed@v).min())
            receipt['ball_lower']=robust_lower(u,eps,v)
            receipt['selected_columns']=candidate[:,[y,z]].tolist()
            receipt['materialized_pair_difference']=v.tolist()
            # Replay the exact original native prefix, with actual original-type
            # unit columns and same physical perturbations; this is not inference
            # with a forced output, only a one-decision score diagnostic.
            if geometry_only:
                conditions.append(dict(signs=signspec,radius=radius,finite_upper=finite,declared_ball_upper=ball,materialized=receipt,native_rows=[]))
                continue
            native=[]
            for i,(prefix,anchor,rows,s) in enumerate(zip(prefixes,anchors,allrows,signspec)):
                for coeff,ref in rows:
                    # Materialized replay covers every observed center,
                    # calibration and reserve arm; no candidate fit after this.
                    r=native_trial(core,prepared,anchor,prefix,coeff,candidate)
                    margin=float(s*(r['score'][y]-r['score'][z]))
                    raw_pair_expected=float(s*(r['read'].double().numpy()@v))
                    native.append(dict(prefix=prefix,coeff=coeff,margin=margin,raw_pair_expected=raw_pair_expected,
                        absolute_raw_rounding=abs(margin-raw_pair_expected),physical_switch=physical_switch(ref,r),
                        read_exact=data_sha256(ref['read'])==data_sha256(r['read']),
                        actual_top1=r['raw_metrics']['raw_argmax'],eventful=r['eventful'],
                        raw_scores=r['score'].tolist(),physical_sha=r['physical_sha'],ticks=r['frames']['ticks'],
                        restored_sha=r['restored_sha'],restored_prefix_sha=r['restored_prefix_sha']))
            native_lower=min(r['margin'] for r in native)
            all_exact=all(r['read_exact'] and r['physical_switch']['physical_equal'] and r['eventful'] for r in native)
            witness_guard=1e-8 + max(r['absolute_raw_rounding'] for r in native)
            tests=[dict(required_margin=m,finite_necessary_exclusion=finite['upper_bound']<m,
                        declared_ball_necessary_exclusion=ball['upper_bound']<m,
                        materialized_finite_witness=all_exact and receipt['finite_observed_lower']-witness_guard>=m and native_lower>=m,
                        materialized_declared_ball_witness=all_exact and receipt['ball_lower']-witness_guard>=m and native_lower>=m)
                   for m in MARGINS]
            conditions.append(dict(signs=signspec,radius=radius,finite_upper=finite,declared_ball_upper=ball,
                                   materialized=receipt,native_min_margin=native_lower,witness_numerical_guard=witness_guard,
                                   native_physical_and_read_exact=all_exact,native_rows=native,margin_tests=tests))
    assert state_hash(core)==original
    return dict(seed=seed,original_sha=original,restored_sha=state_hash(core),pair=PAIR,
        column_norm_cap=CAP,calibration_centers=[r['read'].double().tolist() for r in bases],
        original_pair_difference=v0.tolist(),calibration_radii=eps.tolist(),
        prefix_center_drift=norm(centers[0]-centers[1]),prefixes=prefixes,
        traces=traces,conditions=conditions,free_reference=free_meta,
        native_trial_count=len(traces)+sum(len(c['native_rows']) for c in conditions),
        measured_physical_ticks=sum(len(r['ticks']) for r in traces)+sum(len(r['ticks']) for c in conditions for r in c['native_rows']),
        geometry_only=geometry_only,complete_eventful_coverage=True,artificial_pair_labels=True,
        observations_are_not_future_radius_guarantee=True,full_vocabulary_margin_claimed=False,
        whole_organism_infeasibility_claimed=False,release_permitted=False)


def _json_default(obj):
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj).__name__)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--quick',action='store_true');p.add_argument('--seed',type=int,default=19);p.add_argument('--geometry-only',action='store_true')
    a=p.parse_args();print(json.dumps(study(a.seed,a.quick,a.geometry_only),indent=2,allow_nan=False,default=_json_default))
