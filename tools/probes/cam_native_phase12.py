"""Prospective protected midpoint balance of paired native STOP/GO margins."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import math
import random
import numpy as np
import torch

from tools.probes.cam_native_phase6 import _build_forks
from tools.probes.cam_native_phase8 import fresh_pairs
from tools.probes.cam_native_phase9 import inventory,curriculum,_wave,_same_exposure,_pair,MODULES,POLICIES,retention_delta
from tools.probes.cam_native_phase10 import fresh_inventory as phase10_fresh,train_wave
from tools.probes.cam_native_phase11 import fresh_inventory as phase11_fresh,frontier,treatment,MODE
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_fork_eval import admit_forks
from ziwago.research.cam_pair_balance import balance_directions
from ziwago.research.cam_axis_credit import orthogonal

ARMS=('protected','aligned','balanced','balance_rotated')

def fresh_inventory():
    specs=(('quux basal','basal','bottom-up'),('corge neurons','neurons','predictions'),
           ('not apical','apical','dendrites'),('inhibit dendrites','sensory signals','not'))
    return tuple(_pair(f'xii-fresh-{i}',f'xii-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                 for i,(marker,prefix,tail) in enumerate(specs))

def frozen_offset_bounds(core,calibration,*,margin=.05,radius=2.):
    """Necessary bound on correcting offset with fixed pair separation on the
    prospective frozen training coordinates, not a feasibility claim."""
    W=core.spiking_language_loop.w_projector.detach().cpu().double();cols=core.spiking_language_loop.token_to_col
    Q=calibration['basis'];rows=[]
    for p in calibration['pairs']:
        if p['stop_read'] is None:
            rows.append(dict(pair_id=p['pair_id'],available=False));continue
        s,g=p['stop_read'],p['go_read'];d=s-g;mid=(s+g)*.5
        w=W[:,cols[core.eos_token_id]]-W[:,cols[p['cont']]]
        a,b,rank=balance_directions(mid,d,d,Q)
        sep=float(d@w);h=float(mid@w)
        # Independent support norm, even if a matched rotated direction
        # does not exist. Rank threshold can loosen, never strengthen, bound.
        free=orthogonal(mid,Q);dp=orthogonal(d,Q)
        if float(dp.norm())>1e-10:free=free-dp*torch.dot(free,dp)/torch.dot(dp,dp)
        max_reduction=math.sqrt(2)*radius*float(free.norm())
        need=max(0.,abs(h)-max(0.,sep*.5-margin))
        rows.append(dict(pair_id=p['pair_id'],available=True,reference_sep=sep,reference_h=h,
            reference_min_margin=sep*.5-abs(h),preserved_contrast_insufficient=sep<2*margin-1e-8,
            offset_reduction_needed=need,max_offset_reduction_at_radius=max_reduction,
            midpoint_only_bound_insufficient=need>max_reduction+1e-8,contrast_rank=rank,
            active_norm=float(a.norm()),rotated_norm=float(b.norm())))
    return dict(margin=margin,radius=radius,rows=rows,necessary_only=True)

def run_phase12(seed,*,arms=ARMS):
    if type(seed) is not int or not 0<=seed<=2**32-1 or not arms or len(set(arms))!=len(arms) or any(m not in ARMS for m in arms):raise ValueError('Bounded Phase XII study')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,probe,previous_fresh=inventory();fresh=fresh_inventory()
        admit_forks(core,old+dev+reserve+fresh_pairs()+wave+previous_fresh+phase10_fresh()+phase11_fresh()+fresh)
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
            bounds=frozen_offset_bounds(core,calibration)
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
                    old_training=pre,new_pilot=pilot,baseline=baseline,frozen_offset_bounds=bounds,arms=results,
                    train_family_ids=sorted({p.family_id for p in wave}),fresh_family_ids=[p.family_id for p in fresh],release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(ARMS));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase12(seed,arms=tuple(a.arms));f.append(r)
        print(seed,[(k,v['training']['axis']['balance_events'],v['training']['axis']['final_displacement'],v['evaluation']['free']['fresh']['paired']['both_correct']) for k,v in r['arms'].items()],flush=True)
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='TINY_SYNTHETIC_PROTECTED_MIDPOINT_CREDIT_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,allow_nan=False,indent=2)
if __name__=='__main__':main()
