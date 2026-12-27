"""Offline piecewise native-response twin: actual unlocked Flat prefix decisions.

All interventions are reversible same-prefix, positive-support, exactly row-mass
preserving. Calibration directions and held-out combined directions are fixed
before any terminal native response is examined. No runtime policy/training.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from unittest.mock import patch

import torch

from tools.probes.nightlab_round05_native_response import fixture,_mesh_receipt
from tools.probes.nightlab_round07_prefix_response import _capture_free,_row,_commit
from tools.probes.mesh_delivery_audit import audit_mesh_delivery
from ziwago.organism.trainer_handoff import data_sha256

# Three independent positive-support pair redistributions and one reserved
# orthogonal pair. No target IDs, no rank-guided direction selection.
AXES=((0,0,1),(1,0,1),(2,0,1),(0,2,3))
H=1/32
FLOOR=1e-6
ODD_TOL=.15
EVEN_TOL=.15
FIELDS=('read','score','activity')


def norm(x):return float(x.double().norm())


def redistribute(mesh,coeff):
    if len(coeff)!=len(AXES) or any(not math.isfinite(a) or abs(a)>.5 for a in coeff):
        raise ValueError('bounded four-axis intervention required')
    w=mesh.zone_connection_weights
    prior=w.clone();targets=data_sha256(mesh.zone_targets)
    for (z,i,j),a in zip(AXES,coeff):
        if not a:continue
        d=torch.minimum(prior[z,:,i],prior[z,:,j])*a
        w[z,:,i].copy_(prior[z,:,i]+d)
        w[z,:,j].copy_(prior[z,:,j]-d)
    if not torch.equal(prior>0,w>0) or not torch.equal(prior.sum(-1),w.sum(-1)):
        raise ValueError('intervention violates positive support or exact row mass')
    if targets!=data_sha256(mesh.zone_targets):raise ValueError('physical targets changed')
    return dict(norm=norm(w-prior),weight_sha=data_sha256(w),
                targets_sha=targets,exact_row_sum=True,positive_support=True)


def redistribute_ff(core,delta):
    # Fixed disjoint pairwise redistribution within each of 3 slow FF
    # matrices. A dyadic absolute delta and original uniform row support
    # preserve the represented row mass, including in independent float64.
    if not math.isfinite(delta) or abs(delta)>1/32:raise ValueError('bounded FF stress')
    receipts=[]
    for z,col in enumerate(core.moe_cortex.columns):
        w=col.w_ff.w_slow;old=w.detach().clone()
        d=torch.where((old[:,:32]>0)&(old[:,32:]>0),
                      torch.full_like(old[:,:32],delta),torch.zeros_like(old[:,:32]))
        w[:,:32].copy_(old[:,:32]+d);w[:,32:].copy_(old[:,32:]-d)
        if not torch.equal(old>0,w>0) or not torch.equal(old.sum(-1),w.sum(-1)) or not torch.equal(old.double().sum(-1),w.double().sum(-1)):
            raise ValueError('FF stress violates support or exact row mass')
        receipts.append(dict(zone=z,delta_l2=norm(w-old),weight_sha=data_sha256(w),
                             exact_row_sum=True,positive_support=True))
    return receipts


def state_hash(c):return data_sha256(c.export_runtime_state())


def prefix_anchor(core,prepared,prefix):
    original=state_hash(core)
    with core.evaluation_context():
        core.load_runtime_state(prepared['state'],remove_missing_attributes=True)
        for pos,target in enumerate(prefix):
            ids,logits,out,_=core._language_token_distribution(prepared['q'],list(prefix[:pos]),pos)
            r=_row(core,list(prefix[:pos]),pos,ids,logits,out)
            if not r['eventful'] or target==core.eos_token_id:
                raise RuntimeError('invalid prescribed off-policy prefix')
            _commit(core,out,target,list(prefix[:pos]))
        anchor=core.export_runtime_state()
    assert state_hash(core)==original
    return anchor


def trial(core,prepared,anchor,prefix,coeff,observe=True,ff_delta=None):
    original=state_hash(core);pinned=data_sha256(anchor)
    receipts=[]
    def tick(life,owner,x,**kw):
        out=original_tick(life,owner,x,**kw)
        frame=out.zone_event_frames[-1]
        # Active-zone voltage observations only. Inactive not interpreted as
        # observed zeros, and post-reset potentials not pre-reset voltage.
        a=list(frame.active_zone_ids)
        receipts.append(dict(tick=frame.tick_id,active=a,
            unobserved=sorted(set(range(3))-set(a)),voltage_sha={
                str(z):data_sha256(tuple(getattr(owner.moe_cortex.columns[z].pyr,k).detach().clone()
                                         for k in ('v_d','v_a','v_s'))) for z in a}))
        return out
    original_tick=type(core.life).tick
    with core.evaluation_context():
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        assert state_hash(core)==pinned
        try:
            mesh=core.moe_cortex.synaptic_mesh
            intervention=redistribute(mesh,coeff)
            if ff_delta is not None:intervention['ff_slow_stress']=redistribute_ff(core,ff_delta)
            map_before=_mesh_receipt(mesh)
            with patch.object(type(core.life),'tick',tick) if observe else nullcontext():
                ids,logits,out,_=core._language_token_distribution(prepared['q'],list(prefix),len(prefix))
            row=_row(core,list(prefix),len(prefix),ids,logits,out)
            frames=out.zone_event_frames
            if map_before!=_mesh_receipt(mesh):raise RuntimeError('frozen map changed')
            ledger=audit_mesh_delivery(frames,mesh.zone_targets,mesh.zone_connection_weights,
                                       frozen_map_declared=True)
            row['activity']=row['frames']['mesh'].reshape(-1).clone()
            row['raw_source']=torch.stack([f.mesh_winner_zones.detach().clone() for f in frames])
            row['voltage']=receipts
            row['ledger']=ledger
            row['intervention']=intervention
            row['end_state_sha']=state_hash(core)
        finally:
            core.load_runtime_state(anchor,remove_missing_attributes=True)
            assert state_hash(core)==pinned
    assert state_hash(core)==original
    row['restored_sha']=original;row['restored_prefix_sha']=pinned
    return row


def signature(row):
    f=row['frames']
    return data_sha256(dict(ticks=f['ticks'],active=f['active'],spikes=f['spikes'],
                            final_sources=f['final_sources'],raw_source=row['raw_source'],
                            eventful=row['eventful']))


def switch(base,row):
    a,b=base['frames'],row['frames']
    same_ticks=a['ticks']==b['ticks']
    return dict(same_stratum=signature(base)==signature(row),same_ticks=same_ticks,
                route_changed_ticks=sum(x!=y for x,y in zip(a['active'],b['active'])) if same_ticks else None,
                spike_changes=int((a['spikes']!=b['spikes']).sum()) if same_ticks else None,
                raw_winner_changes=int((base['raw_source']!=row['raw_source']).sum()) if same_ticks else None,
                final_source_changes=int((a['final_sources']!=b['final_sources']).sum()) if same_ticks else None,
                eventful_changed=base['eventful']!=row['eventful'])


def axis_coeff(i,r):
    return [r if j==i else 0. for j in range(len(AXES))]


def local_fit(base,arms):
    slopes={};report={}
    for i,rs in arms.items():
        switches={str(h):switch(base,r) for h,r in rs.items()}
        stable=all(s['same_stratum'] for s in switches.values())
        metrics={};slopes[i]={}
        for field in FIELDS:
            center=base[field].double()
            p,n,p2,n2=[rs[v][field].double() for v in (H,-H,H/2,-H/2)]
            d=(p2-n2)/H;d_big=(p-n)/(2*H)
            scale=max(norm(p2-center),norm(n2-center),FLOOR)
            odd=norm((d_big-d)*H/2)/scale
            even=norm((p2+n2)/2-center)/scale
            even_big=norm((p+n)/2-center)/max(norm(p-center),norm(n-center),FLOOR)
            slopes[i][field]=d
            metrics[field]=dict(odd_disagreement=odd,even_half=even,even_full=even_big,
                                half_delta_norm=scale, slope_norm=norm(d))
            stable=stable and odd<=ODD_TOL and max(even,even_big)<=EVEN_TOL
        report[i]=dict(axis=AXES[i],stable=stable,switches=switches,metrics=metrics,
                       receipts={str(h):dict(intervention=r['intervention'],actual_source_sha=signature(r),
                                            restored_sha=r['restored_sha'],restored_prefix_sha=r['restored_prefix_sha'],
                                            score_sha=data_sha256(r['score']),read_sha=data_sha256(r['read']),
                                            tick_ids=r['frames']['ticks'],voltage=r['voltage'])
                                 for h,r in rs.items()})
    return slopes,report


def gate(base,train_base,fit,coeff):
    # This gate never sees a held-out response. It may inspect the measured
    # zero-intervention baseline for that prefix, but not any trial outcome.
    if signature(base)!=signature(train_base):return 'unmatched_baseline_stratum'
    if any(abs(v)>H/2 for v in coeff) or sum(abs(v) for v in coeff)>H/2:
        return 'outside_local_l1_radius'
    for i,v in enumerate(coeff):
        if not v:continue
        if i not in fit:return 'unidentified_direction'
        if not fit[i]['stable']:return 'unstable_calibration_axis'
    return 'predicted'


def result_row(base,actual,train_base,slopes,fit,coeff,planned_status):
    metrics={}
    for field in FIELDS:
        y=(actual[field]-base[field]).double()
        # Unconditional linear diagnostic (including unstable axes) produces
        # a visible error baseline; unknown components are not assumed learned.
        pred=sum((v*slopes[i][field] for i,v in enumerate(coeff) if i in slopes),
                 torch.zeros_like(y))
        err=norm(y-pred)
        metrics[field]=dict(actual_delta_l2=norm(y),predicted_delta_l2=norm(pred),
                            error_l2=err,zero_baseline_error_l2=norm(y),
                            relative_error=(err/norm(y) if norm(y)>FLOOR else None))
    actual_switch=switch(base,actual)
    return dict(coeff=coeff,gated_prediction=planned_status,
                retrospectively_same_stratum=actual_switch['same_stratum'],
                prediction_switches=actual_switch,metrics=metrics,
                anchor_sha=actual['restored_prefix_sha'],restored_sha=actual['restored_sha'],
                actual_source_sha=signature(actual),base_source_sha=signature(base),
                end_state_sha=actual['end_state_sha'],intervention=actual['intervention'],
                actual_voltage=actual['voltage'],actual_tick_ids=actual['frames']['ticks'],
                actual_active_zones=actual['frames']['active'],actual_top1=actual['raw_metrics']['raw_argmax'])


def summary(rows):
    accepted=[r for r in rows if r['gated_prediction']=='predicted']
    known=[r for r in rows if not r['coeff'][3]]
    same=[r for r in known if r['retrospectively_same_stratum']]
    switched=[r for r in known if not r['retrospectively_same_stratum']]
    def metric_group(group):
        return dict(n=len(group),score_sum_error=sum(r['metrics']['score']['error_l2'] for r in group),
                    score_sum_zero_error=sum(r['metrics']['score']['zero_baseline_error_l2'] for r in group),
                    score_relative_errors=[r['metrics']['score']['relative_error'] for r in group])
    return dict(n=len(rows),predicted=len(accepted),abstained=len(rows)-len(accepted),
                accepted_actual_switches=sum(not r['retrospectively_same_stratum'] for r in accepted),
                known_same_stratum=metric_group(same),known_switched=metric_group(switched),
                accepted_error=metric_group(accepted),all_known=metric_group(known),
                reasons={s:sum(r['gated_prediction']==s for r in rows)
                         for s in sorted(set(r['gated_prediction'] for r in rows))})


def study(seed=19,quick=False):
    core=fixture(seed,capacitance=2.,ff_strength=.05,dwell=6)
    original=state_hash(core)
    prepared,free,free_meta=_capture_free(core)
    contents=[t for t in free[0]['raw_metrics']['order'] if t!=core.eos_token_id]
    train_prefix=[contents[0]];heldout_prefix=[contents[1]]
    anchors=[prefix_anchor(core,prepared,p) for p in (train_prefix,heldout_prefix)]
    zeros=[0.]*4
    bases=[trial(core,prepared,a,p,zeros) for a,p in zip(anchors,(train_prefix,heldout_prefix))]
    # Verify observer parity against identical current anchor, no hook.
    plain=trial(core,prepared,anchors[0],train_prefix,zeros,observe=False)
    assert plain['end_state_sha']==bases[0]['end_state_sha']
    assert signature(plain)==signature(bases[0])
    assert data_sha256(plain['read'])==data_sha256(bases[0]['read'])
    axes=range(3)
    measured={i:{r:trial(core,prepared,anchors[0],train_prefix,axis_coeff(i,r))
                 for r in (H,-H,H/2,-H/2)} for i in axes}
    slopes,fit=local_fit(bases[0],measured)
    # Fixed disjoint held-out combinations, an unknown contact pair, and an
    # intentionally beyond-radius stress arm. No held-out result used by gate.
    combos=[[H/4,H/4,0.,0.],[-H/4,H/4,0.,0.],[H/8,-H/8,H/4,0.],
            [0.,H/4,-H/4,0.],[H/4,0.,H/4,0.],[0.,0.,0.,H/4],
            [H*4,-H*4,0.,0.],[-H*4,0.,H*4,0.],[0.,0.,H/4,0.]]
    if quick:combos=combos[:3]+[combos[5],combos[-2],combos[-1]]
    held=[]
    for p,a,b in zip((train_prefix,heldout_prefix),anchors,bases):
        for v in combos:
            status=gate(b,bases[0],fit,v)
            actual=trial(core,prepared,a,p,v)
            held.append(dict(prefix=p,heldout_prefix=p==heldout_prefix,
                             **result_row(b,actual,bases[0],slopes,fit,v,status)))
    ff_stress=[]
    for d in (-1/128,-1/256,1/256,1/128):
        actual=trial(core,prepared,anchors[0],train_prefix,zeros,ff_delta=d)
        ff_stress.append(dict(delta=d,**switch(bases[0],actual),
                              metrics={f:norm(actual[f]-bases[0][f]) for f in FIELDS},
                              intervention=actual['intervention'],actual_tick_ids=actual['frames']['ticks'],
                              actual_voltage=actual['voltage'],restored_sha=actual['restored_sha'],
                              restored_prefix_sha=actual['restored_prefix_sha']))
    assert state_hash(core)==original
    baseline_prefix_comparison=switch(bases[0],bases[1])
    return dict(ff_stress=ff_stress,baseline_prefix_comparison=baseline_prefix_comparison,seed=seed,anchor_sha=original,restored_sha=state_hash(core),axes=AXES,
                radius=H,odd_tolerance=ODD_TOL,even_tolerance=EVEN_TOL,response_floor=FLOOR,
                no_route_lock_supplied=True,free_reference=free_meta,observer_parity=True,
                calibration_prefix=train_prefix,heldout_prefix=heldout_prefix,
                baseline_strata=[dict(prefix=p,stratum=signature(b),tick_ids=b['frames']['ticks'],
                    active=b['frames']['active'],spike_count=int(b['frames']['spikes'].count_nonzero()),
                    eventful=b['eventful'],anchor_sha=data_sha256(a),voltage=b['voltage'])
                    for p,b,a in zip((train_prefix,heldout_prefix),bases,anchors)],
                calibration=fit,heldout_rows=held,summary=summary(held),
                by_prefix={'same_prefix':summary([r for r in held if not r['heldout_prefix']]),
                           'heldout_prefix':summary([r for r in held if r['heldout_prefix']])},
                trial_count=3+sum(len(v) for v in measured.values())+len(held)+len(ff_stress),
                physical_ticks=sum(len(r['frames']['ticks']) for r in bases+[plain]+
                                   [r for d in measured.values() for r in d.values()])+sum(len(r['actual_tick_ids']) for r in held+ff_stress),
                derivative_claimed=False,language_quality_claimed=False,release_permitted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--quick',action='store_true');p.add_argument('--seed',type=int,default=19)
    a=p.parse_args();print(json.dumps(study(a.seed,a.quick),indent=2,allow_nan=False))
