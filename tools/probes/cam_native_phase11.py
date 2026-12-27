"""Prospective training-only shared-axis credit with old-prefix protection.

Tiny actual native fixture. No frozen candidate install, no axis on inference.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import tempfile
import time
import numpy as np
import torch

from tools.probes.cam_native_phase6 import _build_forks
from tools.probes.cam_native_phase8 import _read_row, fresh_pairs
from tools.probes.cam_native_phase9 import inventory,curriculum,_wave,_same_exposure,_pair,MODULES,POLICIES,retention_delta
from tools.probes.cam_native_phase10 import fresh_inventory as phase10_fresh,_capture_side,train_wave
from tools.probes.cam_direction_coherence import coherence,difference
from tools.probes.cam_directional import protection_basis
from ziwago.organism.trace_anchor import save_trace_anchor,preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import ExposurePlan,yoked_training_trial,training_manifest
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_axis_credit import AxisCreditPolicy,axis_credit_trial,protected_axes
from ziwago.research.cam_fork_eval import admit_forks,score_fork_pairs
from ziwago.research.cam_context_transport import ContextTransport,context_transport_trial
from ziwago.research.cam_context_frontier import _native_distribution
from ziwago.research.cam_quiet import QuietPolicy,settle_quiet,protected_witness
from ziwago.evaluation.native_generation_probe import run_native_generation_probe

ARMS=('base','protected','aligned','rotated')
MODE='consistent'

def fresh_inventory():
    specs=(('quux not','neurons','bottom-up'),('inhibit corge','basal','inhibit'),
           ('corge inhibit','dendrites','apical'),('not quux','sensory signals','basal'))
    return tuple(_pair(f'xi-fresh-{i}',f'xi-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                 for i,(marker,prefix,tail) in enumerate(specs))

def _full_old_side(core,case,charge,remaining,*,temporal_rows=None):
    with core.evaluation_context(strict_content=True),context_transport_trial(core,ContextTransport()) as trace:
        before=int(core.chemistry.tick);core.moe_cortex.release_fast_spike_adaptation()
        raw=core.compute_stimulus_vec64(core.encode_text(case.prompt));bindings=core.role_filler_binder.extract_slot_bindings(case.prompt)
        q,poles,_=core._prepare_language_query(case.prompt,raw,use_ngrams=False,fast=True,role_filler_bindings=bindings,query_preparation_mode=MODE)
        q=core._decoder_query(q,poles).detach().clone();charge(int(core.chemistry.tick)-before)
        if len(poles)!=1 or len(trace['queries'])!=1 or not torch.equal(q.cpu(),trace['queries'][0]['chosen_answer_query']):
            raise RuntimeError('Missing actual old preparation query')
        ids=core.encode_text(case.accepted[0])+[core.eos_token_id];rows=[];vectors=[]
        for pos,target in enumerate(ids):
            remaining();r=_native_distribution(core,q,ids[:pos],pos);charge(r['physical_ticks'])
            x,rawrow=_read_row(core,r,trace);scores=trace['rows'][-1]['vectors']['logits'];col=core.spiking_language_loop.token_to_col[target]
            other=scores.clone();other[col]=-torch.inf
            rows.append(dict(**rawrow,position=pos,target=target,margin=float(scores[col]-other.max()) if x is not None else None))
            if x is not None:
                vectors.append(x.astype(np.float64))
                if temporal_rows is not None:temporal_rows.extend(core.spiking_language_loop.last_mesh_vector_bins.detach().cpu().double().numpy().copy())
        return rows,vectors

def frontier(core,*,train,probe,fresh,old,old_unseen,calibrate=False,calibration=None,training_sha256=None,
             max_seconds=300.,max_ticks=8192,collect_train_geometry=False,collect_temporal_geometry=False):
    if calibrate and (fresh or calibration is not None or not training_sha256):raise ValueError('Calibration strictly train/old only')
    if not calibrate and calibration is None:raise ValueError('Require frozen prospective calibration')
    pinned=_identity(core);source=runtime_source_sha256();clock=int(core.chemistry.tick);used=0;started=time.monotonic()
    def exact():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=clock or runtime_source_sha256()!=source:raise RuntimeError('Exact frontier changed')
    def remaining():
        t=max_seconds-(time.monotonic()-started);p=max_ticks-used
        if t<=0 or p<=0:raise TimeoutError('No partial Phase XI frontier')
        return dict(max_seconds=t,max_physical_ticks=p)
    def charge(n):
        nonlocal used
        used+=n;remaining()
    with tempfile.TemporaryDirectory(prefix='cam_phase11_') as d:
        path=Path(d)/'fixture.pt';receipt=save_trace_anchor(core,path)
        if preflight_trace_anchor(core,path,receipt).get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified frontier source')
    try:
        pairs=tuple(train)+tuple(fresh)
        with core.evaluation_context(strict_content=True):decl=admit_forks(core,pairs)
        exact();by={d['pair_id']:d for d in decl};W=core.spiking_language_loop.w_projector.detach().cpu().double().numpy().copy();cols=core.spiking_language_loop.token_to_col;eos=cols[core.eos_token_id]
        with core.evaluation_context(strict_content=True):
            settle=settle_quiet(core,QuietPolicy(8,.10));charge(settle['physical_ticks']);prepared=_identity(core);witness=protected_witness(core)
            all_rows=[];conditionals=[];fit_rows=[];old_vectors=[];temporal_rows=[]
            for p in pairs:
                d=by[p.pair_id];s,rs=_capture_side(core,p.stop,d,MODE,charge,remaining)
                if _identity(core)!=prepared:raise RuntimeError('STOP capture failed restoration')
                g,rg=_capture_side(core,p.go,d,MODE,charge,remaining)
                if _identity(core)!=prepared:raise RuntimeError('GO capture failed restoration')
                dx=difference(s['decoder'],g['decoder'])
                group='train' if p in train else 'fresh'
                all_rows.append(dict(pair_id=p.pair_id,family_id=p.family_id,group=group,stages={'decoder':dx}))
                c=cols[d['go_answer_ids'][d['position']]];cont=int(d['go_answer_ids'][d['position']]);native=None
                both=rs['eventful'] and rg['eventful']
                if both:
                    v=W[:,eos]-W[:,c];a=float(s['decoder']@v);b=float(-g['decoder']@v);n=float(np.linalg.norm(dx)*np.linalg.norm(v))
                    ss=float(s['logits'][eos]-np.max(np.delete(s['logits'],eos)));gg=float(g['logits'][c]-np.max(np.delete(g['logits'],c)))
                    native=dict(stop_pair_margin=a,go_pair_margin=b,delta_dot_w=float(dx@v),
                        delta_alignment=float(dx@v)/n if n>1e-12 else None,stop_full_margin=ss,go_full_margin=gg,
                        both_full_correct=ss>0 and gg>0,both_eos_signs=rs['eos_margin']>0 and rg['eos_margin']<0)
                conditionals.append(dict(pair_id=p.pair_id,family_id=p.family_id,group=group,cont_token_id=cont,stop=rs,go=rg,both_eventful=both,native=native))
                if collect_train_geometry and group=='train':
                    conditionals[-1]['observed_train_reads']={'stop':s['decoder'].tolist() if s['decoder'] is not None else None,
                                                               'go':g['decoder'].tolist() if g['decoder'] is not None else None}
                if calibrate:
                    fit_rows.append(dict(pair_id=p.pair_id,stop_ids=core.encode_text(p.stop.prompt),go_ids=core.encode_text(p.go.prompt),
                                    prefix=d['prefix'],cont=cont,midpoint=torch.from_numpy((s['decoder']+g['decoder'])/2.) if both else None,
                                    stop_read=torch.from_numpy(s['decoder']) if both else None,go_read=torch.from_numpy(g['decoder']) if both else None,dx=dx))
            geometry=coherence(all_rows,'decoder')
            old_results={}
            for group,ps in (('old',old),('old_unseen',old_unseen)):
                with core.evaluation_context(strict_content=True):ds=admit_forks(core,ps)
                cond=[]
                for p,d in zip(ps,ds,strict=True):
                    rr={}
                    for side,c in (('stop',p.stop),('go',p.go)):
                        row,vec=_full_old_side(core,c,charge,remaining,temporal_rows=temporal_rows if collect_temporal_geometry and calibrate and group=='old' else None);rr[side]=row
                        if _identity(core)!=prepared:raise RuntimeError('Old conditional capture failed rollback')
                        if calibrate and group=='old':old_vectors.extend(vec)
                    cond.append(dict(pair_id=p.pair_id,family_id=p.family_id,**rr))
                old_results[group]=dict(conditional=dict(rows=cond))
            if calibrate:
                raw_axis=geometry['fit_direction']
                axis=torch.tensor(raw_axis,dtype=torch.float64) if raw_axis is not None else torch.zeros(W.shape[0],dtype=torch.float64)
                basis=torch.from_numpy(protection_basis(old_vectors,W.shape[0]))
                for r in fit_rows:
                    dx=r.pop('dx');r['scale']=max(.1,abs(float(dx@axis.numpy()))/2) if dx is not None else .1
                calibration=dict(anchor_sha256=pinned,prepared_sha256=prepared,source_sha256=source,training_sha256=training_sha256,
                               axis=axis,basis=basis,pairs=fit_rows)
                if collect_temporal_geometry:
                    calibration['temporal_basis']=torch.from_numpy(protection_basis(temporal_rows,core.spiking_language_loop.temporal_encoder.shape[0]))
                u,v=protected_axes(axis,basis)
                cal_report=dict(axis=axis.tolist(),basis=basis.tolist(),old_feature_rows=[v.tolist() for v in old_vectors],
                    protected_axis_norm=float(u.norm()),rotated_axis_norm=float(v.norm()),calibration_sha256=data_sha256(calibration),
                    train_pairs=[{k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in r.items()} for r in fit_rows],
                    source_sha256=source,anchor_sha256=pinned,prepared_sha256=prepared,training_sha256=training_sha256)
                if collect_temporal_geometry:cal_report.update(temporal_basis=calibration['temporal_basis'].tolist(),old_temporal_vector_rows=[r.tolist() for r in temporal_rows])
            else:cal_report=None
            fixed=calibration['axis'].numpy();Q=calibration['basis'];u,_=protected_axes(calibration['axis'],Q);u=u.numpy()
            for row,rec in zip(all_rows,conditionals,strict=True):
                dx=row['stages']['decoder']
                w=W[:,eos]-W[:,cols[rec['cont_token_id']]]
                wn=float(np.linalg.norm(w));un=float(np.linalg.norm(fixed));pn=float(np.linalg.norm(u))
                rec.update(fixed_axis_projection=float(dx@fixed) if dx is not None else None,
                           fixed_protected_axis_projection=float(dx@u) if dx is not None else None,
                           fixed_axis_dot_w=float(fixed@w),fixed_protected_axis_dot_w=float(u@w),
                           fixed_axis_weight_cos=float(fixed@w)/(un*wn) if un*wn>1e-12 else None,
                           fixed_protected_axis_weight_cos=float(u@w)/(pn*wn) if pn*wn>1e-12 else None,
                           weight_difference_norm=wn)
            free={}
            groups=[('old',old),('old_unseen',old_unseen),('train_probe',probe)]
            if fresh:groups.append(('fresh',fresh))
            for group,ps in groups:
                with core.evaluation_context(strict_content=True):ds=admit_forks(core,ps)
                cases=[c for p in ps for c in (p.stop,p.go)]
                with context_transport_trial(core,ContextTransport()):
                    f=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,query_preparation_mode=MODE,**remaining())
                charge(f['physical_ticks'])
                if _identity(core)!=prepared:raise RuntimeError('Free rollout failed exact restoration')
                free[group]=dict(paired=score_fork_pairs(ds,f['rows']),case_receipts=[{k:r[k] for k in ('case_id','family_id','observed_output','surface_ids','decision_ids','finish_reason','eventless_decisions','completed_correct','physical_ticks')} for r in f['rows']])
                if group in old_results:old_results[group]['free_case_receipts']=free[group]['case_receipts']
            if protected_witness(core)!=witness:raise RuntimeError('Evaluation changed native protected owner')
    finally:exact()
    return dict(anchor_sha256=pinned,source_sha256=source,anchor_restored=True,physical_ticks=used,seconds=time.monotonic()-started,settled=settle,
                geometry=geometry,conditional=conditionals,signed_differences=[dict(pair_id=r['pair_id'],family_id=r['family_id'],group=r['group'],decoder=r['stages']['decoder'].tolist() if r['stages']['decoder'] is not None else None) for r in all_rows],
                free=free,old=old_results,calibration=cal_report),calibration

def treatment(core,make,indices,anchor,source,plan,calibration,arm,*,repetitions=1,pace='flat'):
    pairs=make();manifest=training_manifest(pairs,MODULES,2,MODE);pos=tuple(j for p in pairs for j in range(len(p.response_ids)+1));start=int(core.chemistry.tick)
    if pos!=plan.positions:raise ValueError('Matched physical position mismatch')
    plan=ExposurePlan(pos,plan.window_ticks,manifest)
    with yoked_training_trial(core,mode='active',positions=pos,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=ContextTransport(),
         query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,policy=ForkCreditPolicy(.5,.15,.5,True),
         train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as credit, axis_credit_trial(core,policy=AxisCreditPolicy(arm,repetitions=repetitions,pace=pace),
         train_pairs=pairs,fork_indices=indices,calibration=calibration,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as axis:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=2,training_modules=MODULES,query_preparation_mode=MODE)
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result['spiking_token_updates'],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit,axis=axis)

def run_phase11(seed,*,arms=ARMS):
    if type(seed) is not int or not 0<=seed<=2**32-1 or not arms or len(set(arms))!=len(arms) or any(m not in ARMS for m in arms):raise ValueError('Bounded Phase XI study')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,probe,previous_fresh=inventory();fresh=fresh_inventory()
        admit_forks(core,old+dev+reserve+fresh_pairs()+wave+previous_fresh+phase10_fresh()+fresh)
        source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
        def restore(state,digest,tick):
            core.load_runtime_state(state,remove_missing_attributes=True)
            if _identity(core)!=digest or data_sha256(state)!=digest or int(core.chemistry.tick)!=tick or runtime_source_sha256()!=source:raise RuntimeError('Exact training origin not restored')
        try:
            make,indices=curriculum(core,old,2,'cam_phase6_train_synthetic')
            pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=0.,pilot=True)
            restore(initial,init,clock)
            pre,_=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=.5,plan=plan);_same_exposure(pilot,pre)
            old_state=core.export_runtime_state();old_sha=data_sha256(old_state);old_clock=int(core.chemistry.tick)
            make,indices=curriculum(core,wave,1,'cam_phase9_counterbalanced_train')
            manifest=training_manifest(make(),MODULES,2,MODE)
            baseline,calibration=frontier(core,train=wave,probe=probe,fresh=(),old=old,old_unseen=dev+reserve,calibrate=True,training_sha256=manifest)
            if _identity(core)!=old_sha:raise RuntimeError('Prospective calibration altered exact old anchor')
            pilot,plan=train_wave(core,make,indices,old_sha,source,'native',pilot=True)
            restore(old_state,old_sha,old_clock);results={}
            for arm in arms:
                trained=treatment(core,make,indices,old_sha,source,plan,calibration,arm);_same_exposure(pilot,trained)
                for a,b in zip(pilot['query_receipts'],trained['query_receipts'],strict=True):
                    if a['prep_tick_before']!=b['prep_tick_before']:raise RuntimeError('Preparation clocks differ')
                e,_=frontier(core,train=wave,probe=probe,fresh=fresh,old=old,old_unseen=dev+reserve,calibration=calibration)
                retention={g:retention_delta(baseline['old'][g],e['old'][g]) for g in ('old','old_unseen')}
                results[arm]=dict(training=trained,evaluation=e,retention=retention,matched_schedule=True)
                restore(old_state,old_sha,old_clock)
        finally:restore(initial,init,clock)
        return dict(seed=seed,source_sha256=source,initial_sha256=init,initial_restored=True,old_sha256=old_sha,
                    old_training=pre,new_pilot=pilot,baseline=baseline,arms=results,
                    train_family_ids=sorted({p.family_id for p in wave}),fresh_family_ids=[p.family_id for p in fresh],release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(ARMS));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase11(seed,arms=tuple(a.arms));f.append(r)
        print(seed,[(k,v['training']['axis']['auxiliary_events'],v['training']['axis']['final_displacement'],v['evaluation']['free']['fresh']['paired']['both_correct']) for k,v in r['arms'].items()],flush=True)
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='TINY_SYNTHETIC_PROSPECTIVE_AXIS_CREDIT_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,allow_nan=False,indent=2)
if __name__=='__main__':main()
