"""Native multiscale temporal representation eligibility with protected pacing.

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

from tools.probes.cam_native_phase14 import fresh_inventory as phase14_fresh

from tools.probes.cam_native_phase15 import fresh_inventory as phase15_fresh,geometry_bounds
from ziwago.research.cam_temporal_eligibility import TemporalCreditPolicy,temporal_credit_trial
from ziwago.research.cam_axis_credit import AxisCreditPolicy,axis_credit_trial
from ziwago.research.cam_yoked_training import ExposurePlan,yoked_training_trial
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport

ARMS=('instant','fast','dual','rotated')

def fresh_inventory():
    specs=(('quux neurons','basal','dendrites'),('corge basal','apical','signals'),
           ('not dendrites','sensory signals','neurons'),('inhibit apical','predictions bottom-up','basal'))
    return tuple(_pair(f'xvi-fresh-{i}',f'xvi-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                 for i,(marker,prefix,tail) in enumerate(specs))

from tools.probes.cam_native_phase13 import frozen_joint_bounds

def temporal_treatment(core,make,indices,anchor,source,plan,calibration,arm):
    pairs=make();manifest=training_manifest(pairs,MODULES,2,MODE);pos=tuple(j for p in pairs for j in range(len(p.response_ids)+1));start=int(core.chemistry.tick)
    if pos!=plan.positions:raise ValueError('Matched physical position mismatch')
    plan=ExposurePlan(pos,plan.window_ticks,manifest)
    with yoked_training_trial(core,mode='active',positions=pos,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=ContextTransport(),
         query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,policy=ForkCreditPolicy(.5,.15,.5,True),
         train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as credit, axis_credit_trial(core,policy=AxisCreditPolicy('joint',repetitions=2,pace='linear'),
         train_pairs=pairs,fork_indices=indices,calibration=calibration,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as axis, temporal_credit_trial(core,policy=TemporalCreditPolicy(arm),
         train_pairs=pairs,calibration=calibration,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as temporal:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=2,training_modules=MODULES,query_preparation_mode=MODE)
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result['spiking_token_updates'],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit,axis=axis,temporal=temporal)

def run_phase16(seed,*,arms=ARMS):
    if type(seed) is not int or not 0<=seed<=2**32-1 or not arms or len(set(arms))!=len(arms) or any(m not in ARMS for m in arms):raise ValueError('Bounded Phase XVI study')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,probe,previous_fresh=inventory();fresh=fresh_inventory()
        admit_forks(core,old+dev+reserve+fresh_pairs()+wave+previous_fresh+phase10_fresh()+phase11_fresh()+phase12_fresh()+phase13_fresh()+phase14_fresh()+phase15_fresh()+fresh)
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
            baseline,calibration=frontier(core,train=wave,probe=probe,fresh=(),old=old,old_unseen=dev+reserve,calibrate=True,training_sha256=manifest,collect_train_geometry=True,collect_temporal_geometry=True)
            if _identity(core)!=old_sha:raise RuntimeError('Prospective calibration altered exact old anchor')
            bounds=frozen_joint_bounds(core,calibration)
            loop=core.spiking_language_loop;W0=loop.w_projector.detach().cpu().double().numpy().copy()
            Q=calibration['basis'].numpy();cols=dict(loop.token_to_col);eos=cols[core.eos_token_id]
            origin_geometry=geometry_bounds(calibration['pairs'],baseline['conditional'],W0,Q,cols,eos)
            pilot,plan=train_wave(core,make,indices,old_sha,source,'native',pilot=True)
            restore(old_state,old_sha,old_clock);results={}
            for arm in arms:
                trained=temporal_treatment(core,make,indices,old_sha,source,plan,calibration,arm);_same_exposure(pilot,trained)
                for a,b in zip(pilot['query_receipts'],trained['query_receipts'],strict=True):
                    if a['prep_tick_before']!=b['prep_tick_before']:raise RuntimeError('Preparation clocks differ')
                e,_=frontier(core,train=wave,probe=probe,fresh=fresh,old=old,old_unseen=dev+reserve,calibration=calibration,collect_train_geometry=True)
                retention={g:retention_delta(baseline['old'][g],e['old'][g]) for g in ('old','old_unseen')}
                post=geometry_bounds(calibration['pairs'],[p for p in e['conditional'] if p['group']=='train'],W0,Q,cols,eos)
                results[arm]=dict(training=trained,evaluation=e,retention=retention,post_geometry=post,matched_schedule=True)
                restore(old_state,old_sha,old_clock)
        finally:restore(initial,init,clock)
        return dict(seed=seed,source_sha256=source,initial_sha256=init,initial_restored=True,old_sha256=old_sha,
                    old_training=pre,new_pilot=pilot,baseline=baseline,frozen_joint_bounds=bounds,origin_geometry=origin_geometry,arms=results,
                    train_family_ids=sorted({p.family_id for p in wave}),fresh_family_ids=[p.family_id for p in fresh],release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(ARMS));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase16(seed,arms=tuple(a.arms));f.append(r)
        print(seed,[(k,v['training']['axis']['joint_events'],v['training']['axis']['final_displacement'],v['evaluation']['free']['fresh']['paired']['both_correct']) for k,v in r['arms'].items()],flush=True)
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='TINY_SYNTHETIC_TEMPORAL_ELIGIBILITY_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,allow_nan=False,indent=2)
if __name__=='__main__':main()
