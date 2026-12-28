"""Joint native receiver: protected training, adaptive CA3 and factorized temporal read."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import math
import random,time
import numpy as np
import torch

from tools.probes.cam_native_phase6 import _build_forks
from tools.probes.cam_native_phase8 import fresh_pairs
from tools.probes.cam_native_phase9 import inventory,curriculum,_wave,_same_exposure,_pair,MODULES,POLICIES
from tools.probes.cam_native_phase10 import fresh_inventory as phase10_fresh,_capture_side,train_wave
from tools.probes.cam_native_phase11 import fresh_inventory as phase11_fresh,frontier,_full_old_side,MODE
from tools.probes.cam_native_phase12 import fresh_inventory as phase12_fresh
from tools.probes.cam_native_phase13 import fresh_inventory as phase13_fresh
from tools.probes.cam_native_phase14 import fresh_inventory as phase14_fresh
from tools.probes.cam_native_phase15 import fresh_inventory as phase15_fresh
from tools.probes.cam_native_phase16 import fresh_inventory as phase16_fresh,temporal_treatment
from tools.probes.cam_directional import protection_basis
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_fork_eval import admit_forks,score_fork_pairs
from ziwago.research.cam_quiet import QuietPolicy,settle_quiet
from ziwago.research.cam_temporal_compression import fit_factors,distortion,temporal_compression_trial
from ziwago.evaluation.native_generation_probe import run_native_generation_probe

from tools.probes.cam_native_phase18 import fresh_inventory as phase18_fresh
from ziwago.research.cam_adaptive_ca3 import AdaptiveCA3Rule,adaptive_read_trial
from ziwago.memory.address_diagnostics import audit_chronological_replay_candidate
from ziwago.memory.hippocampus import _episode_chronology
import gzip,hashlib

ARMS=('dense_nominal','dense_adaptive','factor_nominal','factor_adaptive')
RULE_SHA='04f65d23d3235eb8367086dbb205121177dd6bc0df7708fdab3a238db2d86915'

def load_rule():
    path=Path(__file__).resolve().parents[2]/'docs/archive/cam_phase17_adaptive_ca3_2026-12-27.json.gz'
    with gzip.open(path,'rb') as f:raw=f.read()
    if hashlib.sha256(raw).hexdigest()!=RULE_SHA:raise ValueError('Exact phase XVII calibration receipt required')
    d=json.loads(raw);rule=d['rule']
    for k in ('mean','scale','weight'):rule[k]=tuple(rule[k])
    return AdaptiveCA3Rule(**rule)

RANKS=(4,8,12,16,24,32)
MAX_DEV_ERROR=.10

def fresh_inventory():
    specs=(('quux top-down','neurons','predictions'),('corge bottom-up','basal','signals'),
           ('not predictions','sensory signals','apical'),('inhibit signals','predictions bottom-up','neurons'))
    return tuple(_pair(f'xx-fresh-{i}',f'xx-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                 for i,(marker,prefix,tail) in enumerate(specs))

def collect_input(core,pairs,prepared,charge,remaining):
    rows=[];receipts=[]
    for p in pairs:
        for side,case in (('stop',p.stop),('go',p.go)):
            actual=[]
            rr,_=_full_old_side(core,case,charge,remaining,temporal_rows=actual)
            if _identity(core)!=prepared:raise RuntimeError('Input capture failed exact rollback')
            rows.extend(actual);receipts.append(dict(pair_id=p.pair_id,family_id=p.family_id,side=side,positions=len(rr),
                        eventful_positions=sum(x['eventful'] for x in rr),rows=len(actual)))
    if not rows:raise RuntimeError('No observed native temporal vectors')
    return torch.from_numpy(np.stack(rows)),receipts

def run_integration(core,*,train,old,dev,reserve,fresh,arms,rule):
    pinned=_identity(core);clock=int(core.chemistry.tick);source=runtime_source_sha256()
    started=time.monotonic();used=0
    def remaining():
        t=600-(time.monotonic()-started);p=16384-used
        if t<=0 or p<=0:raise TimeoutError('No partial compression frontier')
        return dict(max_seconds=t,max_physical_ticks=p)
    def charge(n):
        nonlocal used
        used+=n;remaining()
    try:
        with core.evaluation_context(strict_content=True):
            settle=settle_quiet(core,QuietPolicy(8,.10));charge(settle['physical_ticks']);prepared=_identity(core)
            Xold,ro=collect_input(core,old,prepared,charge,remaining)
            Xtrain,rt=collect_input(core,train,prepared,charge,remaining)
            Xdev,rd=collect_input(core,dev,prepared,charge,remaining)
            sets=[{p.family_id for p in ps} for ps in (old,train,dev,reserve,fresh)]
            if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]):raise ValueError('Family split overlap')
            W=core.spiking_language_loop.temporal_encoder.detach().clone()
            Q=torch.from_numpy(protection_basis(Xold.numpy(),W.shape[0]))
            fit={};choices=[]
            for rank in RANKS:
                if rank>min(W.shape[1],W.shape[0]-Q.shape[1]) or (rank+Q.shape[1])*(W.shape[0]+W.shape[1])>=W.numel():continue
                factor=fit_factors(W,Q,Xtrain,rank,method='predictive',source_sha256=source,anchor_sha256=prepared)
                d=distortion(factor,W,Xdev);fit[rank]=factor;choices.append(dict(rank=rank,dev=d,train=distortion(factor,W,Xtrain),old=distortion(factor,W,Xold)))
            if not fit:raise ValueError('No smaller protected factor candidate')
            accepted=next((x['rank'] for x in choices if x['dev']['normalized_error']<=MAX_DEV_ERROR),None)
            chosen=accepted if accepted is not None else min(fit,key=lambda r:abs(r-16))
            # If no dev rank passes, explicitly fall back to dense on factor arms.
            plans={name:(fit[chosen] if name.startswith('factor') and accepted is not None else None) for name in arms}
            metrics={};groups=[('old',old),('reserve',reserve),('fresh',fresh)]
            for arm in arms:
                plan=plans[arm];arm_start=used
                with ExitStack() as stack:
                    receipts=stack.enter_context(temporal_compression_trial(core,plan,anchor_sha256=prepared,source_sha256=source,disposable=True)) if plan is not None else []
                    ca3_receipts=stack.enter_context(adaptive_read_trial(core.life.hippo.episodic,rule,core=core,disposable=True)) if arm.endswith('adaptive') else []
                    free={};conditional=[]
                    for group,ps in groups:
                        ds=admit_forks(core,ps);cases=[c for p in ps for c in (p.stop,p.go)]
                        f=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,query_preparation_mode=MODE,**remaining())
                        charge(f['physical_ticks'])
                        if _identity(core)!=prepared:raise RuntimeError('Native factor free rollback changed owner')
                        free[group]=dict(paired=score_fork_pairs(ds,f['rows']),case_receipts=[{k:r[k] for k in ('case_id','observed_output','completed_correct','finish_reason')} for r in f['rows']])
                        for pair,d in zip(ps,ds,strict=True):
                            s,rs=_capture_side(core,pair.stop,d,MODE,charge,remaining)
                            if _identity(core)!=prepared:raise RuntimeError('Factor STOP rollback')
                            g,rg=_capture_side(core,pair.go,d,MODE,charge,remaining)
                            if _identity(core)!=prepared:raise RuntimeError('Factor GO rollback')
                            conditional.append(dict(group=group,pair_id=pair.pair_id,stop=rs,go=rg,both_eventful=rs['eventful'] and rg['eventful'],
                                both_signs=bool(rs['eventful'] and rg['eventful'] and rs['eos_margin']>0 and rg['eos_margin']<0)))
                if _identity(core)!=prepared:raise RuntimeError('Factor scope mutated prepared native owner')
                metrics[arm]=dict(free=free,conditional=conditional,physical_ticks=used-arm_start,projection_receipts=receipts,adaptive_ca3_receipts=ca3_receipts,
                    factor=None if plan is None else dict(method=plan.method,rank=plan.rank,packed_elements=plan.packed_elements,
                      dense_elements=plan.dense_elements,protected_mapping_drift=plan.frozen_drift,
                      train=distortion(plan,W,Xtrain),old=distortion(plan,W,Xold),dev=distortion(plan,W,Xdev),
                      left_sha256=data_sha256(plan.left),right_sha256=data_sha256(plan.right)))
        if _identity(core)!=pinned or int(core.chemistry.tick)!=clock or runtime_source_sha256()!=source:raise RuntimeError('Factor frontier did not restore native owner')
    finally:
        if _identity(core)!=pinned:raise RuntimeError('Factor frontier rollback failed')
    return dict(prepared=prepared,anchor_sha256=pinned,source_sha256=source,physical_ticks=used,settled=settle,
        old_basis_rank=Q.shape[1],old_rows=len(Xold),train_rows=len(Xtrain),dev_rows=len(Xdev),input_receipts=dict(old=ro,train=rt,dev=rd),
        raw_input_sha256=dict(old=data_sha256(Xold),train=data_sha256(Xtrain),dev=data_sha256(Xdev)),ranks=choices,
        selected_rank=accepted,exploratory_rank=chosen,threshold=MAX_DEV_ERROR,arms=metrics,release_permitted=False,dense_retained=True,rule_evidence_sha256=RULE_SHA)

def run_phase20(seed,arms=ARMS):
    if type(seed) is not int or not 0<=seed<=2**32-1 or not arms or len(set(arms))!=len(arms) or any(m not in ARMS for m in arms):raise ValueError('Bounded Phase XX study')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,probe,previous_fresh=inventory();fresh=fresh_inventory()
        previous=old+dev+reserve+fresh_pairs()+wave+previous_fresh+phase10_fresh()+phase11_fresh()+phase12_fresh()+phase13_fresh()+phase14_fresh()+phase15_fresh()+phase16_fresh()+phase18_fresh()
        earlier={tuple(core.encode_text(c.prompt)) for p in previous for c in (p.stop,p.go)}
        if earlier&{tuple(core.encode_text(c.prompt)) for p in fresh for c in (p.stop,p.go)}:raise ValueError('Fresh prompt collision')
        admit_forks(core,old+dev+reserve+wave+fresh)
        source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
        def restore(state,digest,tick):
            core.load_runtime_state(state,remove_missing_attributes=True)
            if _identity(core)!=digest or int(core.chemistry.tick)!=tick or runtime_source_sha256()!=source:raise RuntimeError('Exact training origin not restored')
        try:
            make,indices=curriculum(core,old,2,'cam_phase6_train_synthetic')
            pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=0.,pilot=True)
            restore(initial,init,clock)
            pre,_=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=.5,plan=plan);_same_exposure(pilot,pre)
            state=core.export_runtime_state();sha=data_sha256(state);tick=int(core.chemistry.tick)
            make,indices=curriculum(core,wave,2,'cam_phase9_counterbalanced_train');manifest=training_manifest(make(),MODULES,2,MODE)
            _,calibration=frontier(core,train=wave,probe=probe,fresh=(),old=old,old_unseen=dev+reserve,calibrate=True,training_sha256=manifest,collect_temporal_geometry=True)
            pilot,plan=train_wave(core,make,indices,sha,source,'native',pilot=True);restore(state,sha,tick)
            trained=temporal_treatment(core,make,indices,sha,source,plan,calibration,'dual');_same_exposure(pilot,trained)
            for a,b in zip(pilot['query_receipts'],trained['query_receipts'],strict=True):
                if a['prep_tick_before']!=b['prep_tick_before']:raise RuntimeError('Preparation clocks differ')
            h=core.life.hippo.episodic;before_replay=_identity(core)
            chronological=audit_chronological_replay_candidate(h)
            replay=dict(episode_rows=len(h.episodes),attested_rows=sum(_episode_chronology(e) is not None for e in h.episodes),
                        attested_bank_pairs=chronological.get('attested_bank_pairs',0),native=chronological.get('native'),
                        candidate=chronological.get('candidate'),offline_only=True,swr_executed=False)
            if _identity(core)!=before_replay:raise RuntimeError('Resident chronology audit changed receiver')
            outcome=run_integration(core,train=wave,old=old,dev=dev,reserve=reserve,fresh=fresh,arms=arms,rule=load_rule())
        finally:restore(initial,init,clock)
        return dict(seed=seed,source_sha256=source,initial_restored=True,training_ticks=trained['physical_ticks'],training_updates=trained['updates'],integration=outcome,replay_preflight=replay,G3_tested=False,release_permitted=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(ARMS));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase20(seed,tuple(a.arms));f.append(r);c=r['integration']
        print(seed,c['old_basis_rank'],c['selected_rank'],c['exploratory_rank'],[(k,v['free']['fresh']['paired']['both_correct']) for k,v in c['arms'].items()],flush=True)
    with a.out.open('x') as out:json.dump(dict(status='TINY_SYNTHETIC_INTEGRATED_NATIVE_CONTROLS_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,indent=2,allow_nan=False)
if __name__=='__main__':main()
