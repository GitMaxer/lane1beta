"""Tiny Flat wake-settlement and same-owner fast-state causal study."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import tempfile
import numpy as np
import torch

from tools.probes.cam_native_phase2 import _build
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import yoked_training_trial,plan_from_pilot,training_manifest
from ziwago.research.cam_quiet_frontier import run_quiet_frontier


def run_phase5(seed,*,fixed_ticks=(0,1,2,4,8,16,24),training_arms=('ordinary','active','hold_eos')):
    if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError('Invalid tiny seed')
    if not training_arms or any(k not in ('ordinary','active','hold_eos') for k in training_arms) or len(set(training_arms))!=len(training_arms):
        raise ValueError('Unknown or duplicate training arm')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c=_build(seed)
        train=[('What neurons','integrate sensory signals'),('What basal','dendrites'),('What apical','predictions')]
        training_ids=[(c.encode_text(q),c.encode_text(a)) for q,a in train];modules=['spiking','dendritic','hippocampus']
        def make_pairs():return [TokenizedDialogPair('cam_phase5_synthetic_fixture',list(q),list(a),2.5,split='train') for q,a in training_ids]
        manifest=training_manifest(make_pairs(),modules,1,'native');positions=tuple(p for _,a in training_ids for p in range(len(a)+1))
        initial=c.export_runtime_state();pinned=data_sha256(initial);source=runtime_source_sha256();start=int(c.chemistry.tick)
        cases=[GenerationCase('reserve-basal','basal','basal integrate',('dendrites',)),
               GenerationCase('reserve-apical','apical','apical inhibit',('predictions',)),
               GenerationCase('reserve-sensory','sensory','neurons sensory',('integrate',)),
               GenerationCase('reserve-signals','sensory','sensory signals',('neurons',))]
        def restore():
            c.load_runtime_state(initial,remove_missing_attributes=True)
            if _identity(c)!=pinned or data_sha256(initial)!=pinned or c.chemistry.tick!=start or runtime_source_sha256()!=source:
                raise RuntimeError('Exact initial fixture not restored')
        results={};plan=None
        try:
            if 'active' in training_arms or 'hold_eos' in training_arms:
                restore()
                with yoked_training_trial(c,mode='observe',positions=positions,training_sha256=manifest,anchor_sha256=pinned,
                                          source_sha256=source,disposable=True) as rows:
                    c.train_wave_with_neuromodulator_reward(make_pairs(),wave_idx=1,training_modules=modules,mesh_recovery_extra_windows=1)
                plan=plan_from_pilot(rows,manifest)
            for name in training_arms:
                restore();mode='observe' if name=='ordinary' else 'active' if name=='active' else 'hold_eos'
                with yoked_training_trial(c,mode=mode,positions=positions,training_sha256=manifest,anchor_sha256=pinned,
                                          source_sha256=source,disposable=True,plan=plan if mode!='observe' else None) as rows:
                    trained=c.train_wave_with_neuromodulator_reward(make_pairs(),wave_idx=1,training_modules=modules)
                post=_identity(c);train_ticks=int(c.chemistry.tick)-start
                with tempfile.TemporaryDirectory(prefix='cam_phase5_') as tmp:
                    path=Path(tmp)/'private-tiny.pt';receipt=save_trace_anchor(c,path)
                    frontier=run_quiet_frontier(c,cases,anchor_path=path,anchor_receipt=receipt,disposable=True,
                            fixed_ticks=fixed_ticks,max_tokens=4,max_physical_ticks=8192,max_seconds=300.)
                if _identity(c)!=post:raise RuntimeError('Posttraining quiet frontier did not restore exact state')
                results[name]=dict(training_physical_ticks=train_ticks,training_updates=trained['spiking_token_updates'],
                                   training_held_credit=sum(r['recovery_credit_held'] for r in rows),training_rows=rows,frontier=frontier)
        finally:restore()
        return dict(seed=seed,initial_sha256=pinned,source_sha256=source,initial_restored=True,training_manifest=manifest,
                    plan= None if plan is None else dict(positions=list(plan.positions),window_ticks=[list(x) for x in plan.window_ticks]),
                    arms=results,G3_tested=False,release_permitted=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=[17,31,53]);p.add_argument('--ticks',nargs='+',type=int,default=[0,1,2,4,8,16,24]);p.add_argument('--training',nargs='+',default=['ordinary','active','hold_eos']);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and 1–5 unique fixture seeds')
    report={'status':'TINY_SYNTHETIC_QUIET_DYNAMICS_DIAGNOSTIC_NOT_ACCEPTED','fixtures':[run_phase5(s,fixed_ticks=tuple(a.ticks),training_arms=tuple(a.training)) for s in a.seeds],
            'G3_tested':False,'release_permitted':False}
    with a.out.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    for sub in report['fixtures']:
        for name,arm in sub['arms'].items():print(sub['seed'],name,[(k,v['summary']['eventful_onsets'],v['summary']['completed_correct']) for k,v in arm['frontier']['arms'].items()])


if __name__=='__main__':main()
