"""Independent native fixed-read content ceilings and actual free-prefix checks.

Only tiny synthetic grammar and read-only actual Flat CPU observations.
No runtime edits, fitted weights, slot materialization or free-generation
success claim. Pair bound is independently enumerated simplex support.
"""
from __future__ import annotations

import argparse
import itertools
import functools
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tools.probes.nightlab_round13_teacher_alignment import (
    owner,cases,capture,WORDS,ENTITIES,EOS,VOCAB)
from ziwago.organism.trainer_handoff import data_sha256

CONTENT=tuple(WORDS[e] for e in ENTITIES)
CAP=1.0002201
MARGIN=.1


def pair_enumeration(features,labels,a,b,cap=CAP):
    """Enumerate all active supports (at most eight rows); no FW solver used.

    KKT least-squares generates possible simplex witnesses. Every accepted
    vector is explicitly nonnegative and normalized; the evaluated ceiling
    is necessary regardless of whether search was complete/optimal.
    """
    x=np.asarray(features,dtype=np.float64);labels=np.asarray(labels)
    if x.ndim!=2 or labels.shape!=(len(x),) or labels.dtype.kind not in 'iu' or not np.isfinite(x).all():
        raise ValueError('finite native rows and exact token IDs required')
    idx=np.flatnonzero((labels==a)|(labels==b))
    if not 2<=len(idx)<=8 or set(labels[idx])!={a,b}:raise ValueError('bounded two-label support required')
    signed=x[idx]*np.where(labels[idx]==a,1.,-1.)[:,None]
    best=None
    for k in range(1,len(idx)+1):
        for subset in itertools.combinations(range(len(idx)),k):
            sub=signed[list(subset)]
            gram=sub@sub.T
            mat=np.block([[gram,np.ones((k,1))],[np.ones((1,k)),np.zeros((1,1))]])
            rhs=np.zeros(k+1);rhs[-1]=1.
            sol=np.linalg.lstsq(mat,rhs,rcond=None)[0][:k]
            if np.any(sol < -1e-10):continue
            val=np.maximum(sol,0)
            if val.sum()<=0:continue
            val/=val.sum()
            lam=np.zeros(len(idx));lam[list(subset)]=val
            if np.any(lam<0) or not np.isclose(lam.sum(),1.,atol=1e-12,rtol=0):raise RuntimeError('invalid simplex')
            mu=lam@signed
            raw=2*cap*np.linalg.norm(mu)
            guard=2*cap*np.max(np.abs(signed))*np.finfo(float).eps*32*(len(idx)+x.shape[1]+16)*np.sqrt(x.shape[1])
            r=dict(tokens=[int(a),int(b)],positions=idx.tolist(),
                   support=[dict(position=int(idx[i]),weight=float(lam[i])) for i in np.flatnonzero(lam)],
                   raw_upper=float(raw),numerical_guard=float(guard),upper=float(raw+guard),exclude_margin=bool(raw+guard<MARGIN))
            if best is None or r['upper']<best['upper']:best=r
    if best is None:raise RuntimeError('no valid simplex witness')
    return best


def independent_pairs(x,y):
    return [pair_enumeration(x,y,a,b) for a,b in itertools.combinations(CONTENT,2)]


def physical_capture(core,case,aligned,free=False):
    """Read actual frame arrays immediately after tick, not stale columns."""
    cls=type(core.life);original_tick=cls.tick;frames={}
    @functools.wraps(original_tick)
    def hook(life,owner,*args,**kwargs):
        out=original_tick(life,owner,*args,**kwargs)
        for f in out.zone_event_frames:
            if f.tick_id in frames:raise RuntimeError('duplicate physical tick receipt')
            frames[f.tick_id]=dict(tick=f.tick_id,active=list(f.active_zone_ids),
                spikes=f.spikes_by_zone.detach().clone(),
                raw_source=f.mesh_winner_zones.detach().clone(),
                final_source=f.mesh_final_source.detach().clone(),
                activity=f.mesh_activity.detach().clone())
        return out
    with patch.object(cls,'tick',hook):
        rows,result,sha=capture(core,case,aligned,free=free)
    matched=[]
    for row in rows:
        wanted=[frames[t] for t in row['tick_ids']]
        assert len(wanted)==len(row['tick_ids'])
        matched.append(wanted)
    return rows,result,sha,matched,len(frames)


def switch(rows,matched,i,other,other_matched,j):
    a,b=rows[i],other[j];af,bf=matched[i],other_matched[j]
    same_ticks=a['tick_ids']==b['tick_ids']
    base=dict(left_prefix=list(a['prefix']),right_prefix=list(b['prefix']),
              prefix_equal=a['prefix']==b['prefix'],same_ticks=same_ticks,
              read_l2=float((a['read'].double()-b['read'].double()).norm()),
              score_l2=float((a['logits'].double()-b['logits'].double()).norm()),
              read_exact=data_sha256(a['read'])==data_sha256(b['read']),
              physical_exact=a['physical_sha']==b['physical_sha'],
              eventful_both=a['eventful'] and b['eventful'])
    if same_ticks:
        base.update(route_changed_ticks=sum(x['active']!=y['active'] for x,y in zip(af,bf)),
                    spike_changes=sum(int((x['spikes']!=y['spikes']).sum()) for x,y in zip(af,bf)),
                    raw_source_changes=sum(int((x['raw_source']!=y['raw_source']).sum()) for x,y in zip(af,bf)),
                    final_source_changes=sum(int((x['final_source']!=y['final_source']).sum()) for x,y in zip(af,bf)))
    else:base.update(route_changed_ticks=None,spike_changes=None,raw_source_changes=None,final_source_changes=None)
    return base


def study(seed,free_all=False):
    c=owner(seed);anchor=data_sha256(c.export_runtime_state())
    base_w=c.spiking_language_loop.w_projector.detach().clone()
    records=[];free_checks=[];total_ticks=0
    for case in cases():
        cached={}
        for arm in (False,True):
            rows,out,sha,frames,n=physical_capture(c,case,arm)
            total_ticks+=n;assert sha==anchor
            assert len(rows)==2 and all(r['eventful'] for r in rows)
            cached[arm]=(rows,frames)
            if case.split!='dev' or not free_all:continue
            actual,free_out,sha,actual_frames,n=physical_capture(c,case,arm,free=True)
            total_ticks+=n;assert sha==anchor
            comparisons=[]
            for pos,(a,b) in enumerate(zip(rows,actual)):
                rec=switch(rows,frames,pos,actual,actual_frames,pos)
                # Only matching committed prefixes can be used as evidence
                # for the same canonical target. Nonmatching prefixes compare
                # trajectories descriptively; their label is NOT inherited.
                rec['canonical_target_applicable']=rec['prefix_equal']
                rec['position']=pos;comparisons.append(rec)
            replay=[]
            surface=free_out['surface_ids']
            if surface and surface[0]!=EOS and len(actual)>1:
                text=c.decode_token(surface[0]).strip()
                assert c.encode_text(text)==[surface[0]]
                actual_prefix_case=replace(case,response=text)
                rr,_,sha,rr_frames,n=physical_capture(c,actual_prefix_case,arm)
                total_ticks+=n;assert sha==anchor
                for pos,(a,b) in enumerate(zip(rr,actual)):
                    if a['prefix']!=b['prefix']:break
                    q=switch(rr,rr_frames,pos,actual,actual_frames,pos);q['position']=pos;replay.append(q)
            free_checks.append(dict(case=vars(case),aligned=arm,free=free_out,comparisons=comparisons,
                                    same_actual_prefix_teacher_replay=replay,
                                    free_rows=[dict(prefix=list(r['prefix']),eventful=r['eventful'],read_sha=data_sha256(r['read']),
                                                    physical_sha=r['physical_sha'],ticks=r['tick_ids'],
                                                    actual_raw_logits=r['logits'].tolist()) for r in actual],
                                    exact_canonical_surface=surface==[WORDS[case.response]],
                                    exact_canonical_decisions=free_out['decision_ids']==[WORDS[case.response],EOS]))
        plain=cached[False][0];aligned=cached[True][0]
        for pos,(a,b) in enumerate(zip(plain,aligned)):
            records.append(dict(family=case.family,split=case.split,role=case.role,position=pos,
                               target=WORDS[case.response] if pos==0 else EOS,plain=a,aligned=b))
    assert data_sha256(c.export_runtime_state())==anchor and data_sha256(c.spiking_language_loop.w_projector)==data_sha256(base_w)
    geometry={}
    for arm in ('plain','aligned'):
        geometry[arm]={}
        for split in ('train','dev'):
            content=[r for r in records if r['split']==split and r['position']==0]
            x=torch.stack([r[arm]['read'] for r in content]).double().numpy()
            y=np.array([r['target'] for r in content],dtype=np.int64)
            pair=independent_pairs(x,y);lowest=min(pair,key=lambda r:r['upper'])
            geometry[arm][split]=dict(content_rows=len(x),matrix_rank=int(np.linalg.matrix_rank(x)),
                    pair_bounds=pair,weakest=lowest,read_values=x.tolist(),labels=y.tolist(),
                    full_registered_vocabulary=VOCAB,cap=CAP,required_margin=MARGIN)
    data_sha=data_sha256(records)
    prior=None
    if seed in (19,23):
        old=json.loads((Path(__file__).resolve().parents[2]/'docs/research/night-lab-20261227'/f'round-15-speech-margin-seed{seed}.json').read_text())
        prior=dict(prior_native_data_sha=old['native_data_sha'],data_exact=data_sha==old['native_data_sha'],
                   anchor_exact=anchor==old['raw_anchor'],projector_exact=data_sha256(base_w)==old['native_projector_sha'])
    # Canonical vs actual free prefix, compare only eligible matching rows.
    matching=[r for f in free_checks for r in f['comparisons'] if r['prefix_equal']]
    mismatched=[r for f in free_checks for r in f['comparisons'] if not r['prefix_equal']]
    actual_match=[r for f in free_checks for r in f['same_actual_prefix_teacher_replay']]
    return dict(seed=seed,anchor=anchor,restored=data_sha256(c.export_runtime_state()),
                native_data_sha=data_sha,projector_sha=data_sha256(base_w),prior_replication=prior,
                canonical_positions_per_arm=len(records),physical_ticks_observed=total_ticks,
                geometry=geometry,free_checks=free_checks,
                summary=dict(free_sequences=len(free_checks),actual_canonical_decision_success=sum(f['exact_canonical_decisions'] for f in free_checks),
                             matching_canonical_prefixes=len(matching),matching_read_exact=sum(r['read_exact'] for r in matching),
                             matching_physical_exact=sum(r['physical_exact'] for r in matching),
                             mismatched_prefixes=len(mismatched),mismatched_max_read_drift=max((r['read_l2'] for r in mismatched),default=None),
                             mismatched_route_changes=sum((r['route_changed_ticks'] or 0) for r in mismatched),
                             mismatched_spike_changes=sum((r['spike_changes'] or 0) for r in mismatched),
                             mismatched_final_source_changes=sum((r['final_source_changes'] or 0) for r in mismatched),
                             same_actual_prefix_replay_rows=len(actual_match),
                             same_actual_prefix_read_exact=sum(r['read_exact'] for r in actual_match),
                             same_actual_prefix_physical_exact=sum(r['physical_exact'] for r in actual_match)),
                scoped_fixed_captured_read_necessary_only=True,full_organism_infeasibility_claimed=False,
                native_free_success_claimed=False,release_permitted=False)


def verify_r15_physical_evidence():
    """Independent arithmetic/materialization recheck of archived actual R15 reads."""
    from tools.probes.nightlab_round05_native_response import fixture
    path=Path(__file__).resolve().parents[2]/'docs/research/night-lab-20261227/round-15-physical-margin-evidence.json'
    r=json.loads(path.read_text())
    c=fixture(19,capacitance=2.,ff_strength=.05,dwell=6)
    anchor=data_sha256(c.export_runtime_state())
    if anchor!=r['original_sha']:raise RuntimeError('R15 fixture original raw identity differs')
    w=c.spiking_language_loop.w_projector.detach().clone()
    ids=list(c.spiking_language_loop.token_ids);y,z=map(ids.index,r['pair'])
    v0=(w[:,y].double()-w[:,z].double()).numpy()
    assert np.array_equal(v0,np.asarray(r['original_pair_difference']))
    centers=np.asarray(r['calibration_centers'])
    eps=np.asarray(r['calibration_radii'])
    traces=r['traces']
    assert all(data_sha256(torch.tensor(t['read_values'],dtype=w.dtype))==t['read_sha'] for t in traces)
    values=np.asarray([t['read_values'] for t in traces])
    index=[r['prefixes'].index(t['prefix']) for t in traces]
    cap=float(r['column_norm_cap']);checks=[]
    for condition in r['conditions']:
        signs=np.asarray(condition['signs']);radius=float(condition['radius'])
        b=np.sqrt(2)*radius;l=max(0.,np.linalg.norm(v0)-b);u=min(2*cap,np.linalg.norm(v0)+b)
        upper_diffs=[]
        for key,x,e in [('finite_upper',values*signs[index,None],np.zeros(len(values))),
                        ('declared_ball_upper',centers*signs[:,None],eps)]:
            saved=condition[key];lam=np.zeros(len(x))
            for q in saved['support']:lam[q['index']]=q['weight']
            assert np.all(lam>=0) and np.isclose(lam.sum(),1.,atol=1e-12,rtol=0.)
            mu=lam@x;en=float(lam@e);nm=np.linalg.norm(mu);q=nm-en
            actual=min(float(mu@v0)+b*nm-en*l,2*cap*nm-en*l,q*(u if q>=0 else l))
            delta=abs(actual-saved['raw_upper_bound'])
            assert delta<1e-12
            upper_diffs.append(delta)
        materialized=w.clone();materialized[:,[y,z]]=torch.tensor(condition['materialized']['selected_columns'],dtype=w.dtype)
        assert data_sha256(materialized)==condition['materialized']['payload_sha']
        final_radius=float((materialized.double()-w.double()).norm())
        norms=materialized[:,[y,z]].double().norm(dim=0).tolist()
        assert final_radius<=radius and max(norms)<=cap
        v=(materialized[:,y].double()-materialized[:,z].double()).numpy()
        finite=float(np.min((values*signs[index,None])@v))
        ball=float(np.min((centers*signs[:,None])@v-eps*np.linalg.norm(v)))
        assert abs(finite-condition['materialized']['finite_observed_lower'])<1e-12
        assert abs(ball-condition['materialized']['ball_lower'])<1e-12
        raw_min=[]
        for row in condition['native_rows']:
            t=next(t for t in traces if t['prefix']==row['prefix'] and t['coeff']==row['coeff'])
            assert row['read_exact'] and row['physical_switch']['physical_equal'] and row['physical_sha']==t['physical_sha']
            raw=signs[r['prefixes'].index(row['prefix'])]*(row['raw_scores'][y]-row['raw_scores'][z])
            assert abs(raw-row['margin'])<1e-6
            raw_min.append(float(raw))
        checks.append(dict(signs=condition['signs'],radius=radius,upper_raw_recheck_differences=upper_diffs,
                           final_radius=final_radius,final_column_norms=norms,materialized_payload_sha=data_sha256(materialized),
                           finite_lower=finite,ball_lower=ball,actual_replay_pair_min=min(raw_min),replayed_rows=len(raw_min)))
    assert data_sha256(c.export_runtime_state())==anchor
    return dict(raw_anchor_exact=True,raw_anchor=anchor,restored=data_sha256(c.export_runtime_state()),
                independently_recomputed_read_hashes=len(traces),conditions=checks,scope='arithmetic and exact reconstructed materialized payload from archived physical rows; not new native replay')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=73);p.add_argument('--free-all',action='store_true');p.add_argument('--verify-physical-artifact',action='store_true')
    a=p.parse_args();print(json.dumps(verify_r15_physical_evidence() if a.verify_physical_artifact else study(a.seed,a.free_all),indent=2,allow_nan=False))
