"""Repeated physical TRAIN visits and receipt-driven paired credit memory.

The auxiliary solver is a local request on actual mixed-time TRAIN evidence,
not a fitted forward head or replacement for native SGD/physical ticks.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch

from tools.probes.cam_native_phase6 import _build_forks
from tools.probes.cam_native_phase8 import fresh_pairs
from tools.probes.cam_native_phase9 import inventory,curriculum,_wave,_same_exposure,_pair,MODULES,POLICIES,retention_delta
from tools.probes.cam_native_phase10 import fresh_inventory as phase10_fresh,train_wave
from tools.probes.cam_native_phase11 import fresh_inventory as phase11_fresh,frontier,treatment,MODE
from tools.probes.cam_native_phase12 import fresh_inventory as phase12_fresh
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_fork_eval import admit_forks

from tools.probes.cam_native_phase13 import fresh_inventory as phase13_fresh

ARMS=('protected','joint','joint_memory','joint_memory_rotated')

def fresh_inventory():
    specs=(('quux basal','dendrites','predictions'),('corge neurons','apical','basal'),
           ('not apical','sensory signals','corge'),('inhibit dendrites','predictions bottom-up','quux'))
    return tuple(_pair(f'xiv-fresh-{i}',f'xiv-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                 for i,(marker,prefix,tail) in enumerate(specs))

from tools.probes.cam_native_phase13 import frozen_joint_bounds
from tools.probes.sll_margin_certificate import margin_infeasibility_witness

def simultaneous_bounds(core,calibration):
    """All observed frozen pair rows, one shared final projector budget."""
    loop=core.spiking_language_loop;W=loop.w_projector.detach().cpu().double().numpy()
    cols=loop.token_to_col;eos=cols[core.eos_token_id]
    X=[];y=[];z=[];labels=[]
    for p in calibration['pairs']:
        if p['stop_read'] is None:continue
        c=cols[p['cont']]
        X.extend([p['stop_read'].numpy(),p['go_read'].numpy()]);y.extend([eos,c]);z.extend([c,eos]);labels.extend([(p['pair_id'],'stop'),(p['pair_id'],'go')])
    if not X:return dict(available=False)
    Q=calibration['basis'].numpy()
    kwargs=dict(radius=2.,iterations=128)
    if Q.shape[1]:kwargs.update(protected_basis=Q,protected_radius=1e-5)
    X=np.stack(X);pos=np.arange(len(X));y=np.array(y);z=np.array(z)
    witness=margin_infeasibility_witness(X,W,pos,y,z,.05,**kwargs)
    check=margin_infeasibility_witness(X,W,pos,y,z,.05,**kwargs,witness=witness['witness']['lambda'])
    return dict(available=True,labels=labels,witness=witness,rechecked=check,installed=False,
                frozen_only=True,full_vocab_competitors_included=False)

def run_phase14(seed,*,arms=ARMS):
    if type(seed) is not int or not 0<=seed<=2**32-1 or not arms or len(set(arms))!=len(arms) or any(m not in ARMS for m in arms):raise ValueError('Bounded Phase XIV study')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,probe,previous_fresh=inventory();fresh=fresh_inventory()
        admit_forks(core,old+dev+reserve+fresh_pairs()+wave+previous_fresh+phase10_fresh()+phase11_fresh()+phase12_fresh()+phase13_fresh()+fresh)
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
            make,indices=curriculum(core,wave,2,'cam_phase9_counterbalanced_train')
            manifest=training_manifest(make(),MODULES,2,MODE)
            baseline,calibration=frontier(core,train=wave,probe=probe,fresh=(),old=old,old_unseen=dev+reserve,calibrate=True,training_sha256=manifest)
            if _identity(core)!=old_sha:raise RuntimeError('Prospective calibration altered exact old anchor')
            bounds=frozen_joint_bounds(core,calibration)
            simultaneous=simultaneous_bounds(core,calibration)
            pilot,plan=train_wave(core,make,indices,old_sha,source,'native',pilot=True)
            restore(old_state,old_sha,old_clock);results={}
            for arm in arms:
                trained=treatment(core,make,indices,old_sha,source,plan,calibration,arm,repetitions=2);_same_exposure(pilot,trained)
                for a,b in zip(pilot['query_receipts'],trained['query_receipts'],strict=True):
                    if a['prep_tick_before']!=b['prep_tick_before']:raise RuntimeError('Preparation clocks differ')
                e,_=frontier(core,train=wave,probe=probe,fresh=fresh,old=old,old_unseen=dev+reserve,calibration=calibration)
                retention={g:retention_delta(baseline['old'][g],e['old'][g]) for g in ('old','old_unseen')}
                results[arm]=dict(training=trained,evaluation=e,retention=retention,matched_schedule=True)
                restore(old_state,old_sha,old_clock)
        finally:restore(initial,init,clock)
        return dict(seed=seed,source_sha256=source,initial_sha256=init,initial_restored=True,old_sha256=old_sha,
                    old_training=pre,new_pilot=pilot,baseline=baseline,frozen_joint_bounds=bounds,simultaneous_bounds=simultaneous,arms=results,
                    train_family_ids=sorted({p.family_id for p in wave}),fresh_family_ids=[p.family_id for p in fresh],release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(ARMS));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase14(seed,arms=tuple(a.arms));f.append(r)
        print(seed,[(k,v['training']['axis']['joint_events'],v['training']['axis']['final_displacement'],v['evaluation']['free']['fresh']['paired']['both_correct']) for k,v in r['arms'].items()],flush=True)
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='TINY_SYNTHETIC_REPEATED_PAIR_MEMORY_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,allow_nan=False,indent=2)
if __name__=='__main__':main()
