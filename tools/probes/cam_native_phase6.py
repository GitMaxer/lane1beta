"""Synthetic contextual EOS fork study on actual tiny Flat, never G3."""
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
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_fork_eval import ForkPair,admit_forks,run_fork_benchmark


def _build_forks(seed):
    c=_build(seed)
    # Tiny synthetic vocabulary; no external model or semantic parser. The
    # existing 32-vector fixture provides native token representations.
    raw=dict(c._id_to_token_raw)
    for i,word in enumerate([f'cuefam{i}' for i in range(10)]+['halt','next','done','more'],16):raw[i]=' '+word
    c._id_to_token_raw=raw
    reverse={v.strip().lower():k for k,v in raw.items()}
    c.encode_text=lambda text:[reverse.get(w.strip('.,?!').lower(),8) for w in text.split()] or [0]
    c.spiking_language_loop.ensure_tokens(sorted(raw))
    spec=[('neurons','integrate'),('basal','dendrites'),('sensory signals','apical'),('predictions bottom-up','top-down'),
          ('neurons','dendrites'),('sensory signals','integrate'),
          ('neurons','signals'),('basal','predictions'),('sensory signals','dendrites'),('predictions bottom-up','apical')]
    inventory=[]
    for i,(prefix,tail) in enumerate(spec):
        # Two cue word forms counterbalanced at both fork positions in train
        # and reserve. Both prompts have equal token count and item content.
        cue0,cue1=('halt','next') if i%2==0 else ('done','more')
        answer=prefix+' '+tail;fam=f'family-{i}'
        inventory.append(ForkPair(f'fork-{i}',fam,
            GenerationCase(f'{fam}-stop',fam,f'cuefam{i} {cue0} {answer}',(prefix,)),
            GenerationCase(f'{fam}-go',fam,f'cuefam{i} {cue1} {answer}',(answer,))))
    train,dev,reserve=tuple(inventory[:4]),tuple(inventory[4:6]),tuple(inventory[6:])
    all_decl=admit_forks(c,inventory)
    return c,train,dev,reserve,all_decl


def run_phase6(seed,*,repetitions=2,arms=('ordinary','ce_active','ce_hold_eos','contrast_active','contrast_hold_eos','contrast_all_active','contrast_all_hold_eos')):
    if type(seed) is not int or not 0<=seed<=2**32-1 or type(repetitions) is not int or not 1<=repetitions<=3:raise ValueError('Bounded tiny fixture required')
    if not arms or len(set(arms))!=len(arms) or any(x not in ('ordinary','ce_active','ce_hold_eos','contrast_active','contrast_hold_eos','contrast_all_active','contrast_all_hold_eos') for x in arms):raise ValueError('Unknown phase VI treatment')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c,train,dev,reserve,decl=_build_forks(seed);modules=['spiking','dendritic','hippocampus'];cases=[];fork_indices=[]
        for rep in range(repetitions):
            ordered=list(train) if rep%2==0 else list(reversed(train))
            for i,p in enumerate(ordered):
                k=len(cases)
                if (i+rep)%2==0:cases.extend((p.stop,p.go));fork_indices.append((k,k+1))
                else:cases.extend((p.go,p.stop));fork_indices.append((k+1,k))
        def make_pairs():return [TokenizedDialogPair('cam_phase6_train_synthetic',c.encode_text(x.prompt),c.encode_text(x.accepted[0]),2.5,split='train') for x in cases]
        manifest=training_manifest(make_pairs(),modules,1,'native');positions=tuple(p for x in make_pairs() for p in range(len(x.response_ids)+1))
        initial=c.export_runtime_state();pinned=data_sha256(initial);source=runtime_source_sha256();start=int(c.chemistry.tick)
        plan=None;out={};pilot=[]
        def restore():
            c.load_runtime_state(initial,remove_missing_attributes=True)
            if _identity(c)!=pinned or data_sha256(initial)!=pinned or int(c.chemistry.tick)!=start or runtime_source_sha256()!=source:raise RuntimeError('Exact initial fork-training owner not restored')
        try:
            if any(k!='ordinary' for k in arms):
                restore()
                with yoked_training_trial(c,mode='observe',positions=positions,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True) as pilot:
                    c.train_wave_with_neuromodulator_reward(make_pairs(),wave_idx=1,training_modules=modules,mesh_recovery_extra_windows=1)
                plan=plan_from_pilot(pilot,manifest)
            for name in arms:
                restore();mode='observe' if name=='ordinary' else 'hold_eos' if name.endswith('hold_eos') else 'active'
                policy=ForkCreditPolicy(.5 if name.startswith('contrast') else 0.,.15,.5,name.startswith('contrast_all'));pairs=make_pairs()
                with yoked_training_trial(c,mode=mode,positions=positions,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,
                        disposable=True,plan=plan if mode!='observe' else None) as exposure, fork_training_trial(c,policy=policy,train_pairs=pairs,
                        fork_indices=fork_indices,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True) as credit:
                    trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=modules)
                if mode!='observe' and any(a['frame_tick_ids']!=b['frame_tick_ids'] for a,b in zip(pilot,exposure,strict=True)):
                    raise ValueError('Training exposure clocks do not match pilot')
                post=_identity(c);ticks=int(c.chemistry.tick)-start
                with tempfile.TemporaryDirectory(prefix='cam_phase6_') as d:
                    path=Path(d)/'fixture.pt';receipt=save_trace_anchor(c,path)
                    dev_r=run_fork_benchmark(c,dev,anchor_path=path,anchor_receipt=receipt,disposable=True,level='dev')
                    reserve_r=run_fork_benchmark(c,reserve,anchor_path=path,anchor_receipt=receipt,disposable=True,level='reserve')
                if _identity(c)!=post:raise RuntimeError('Posttraining fork benchmark did not restore exact state')
                out[name]=dict(training_physical_ticks=ticks,training_updates=trained['spiking_token_updates'],training_eventless=trained['spiking_eventless_tokens'],
                               training_held_credit=sum(r['recovery_credit_held'] for r in exposure),training_rows=exposure,fork_credit=credit,
                               policy=dict(gain=policy.gain,margin=policy.margin,temperature=policy.temperature,include_all_legal=policy.include_all_legal),dev=dev_r,reserve=reserve_r)
        finally:restore()
        return dict(seed=seed,source_sha256=source,initial_sha256=pinned,initial_restored=True,training_manifest=manifest,
                    training_targets=len(positions),training_fork_pairs=len(fork_indices),repetitions=repetitions,
                    split_families={'train':[p.family_id for p in train],'dev':[p.family_id for p in dev],'reserve':[p.family_id for p in reserve]},
                    all_declarations=decl,arms=out,plan=None if plan is None else dict(window_ticks=[list(w) for w in plan.window_ticks]),
                    pilot_training_rows=pilot,G3_tested=False,release_permitted=False,holdout_tuning=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--repetitions',type=int,default=2)
    p.add_argument('--arms',nargs='+',default=['ordinary','ce_active','ce_hold_eos','contrast_active','contrast_hold_eos','contrast_all_active','contrast_all_hold_eos']);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and 1–5 unique fixture seeds')
    result={'status':'TINY_SYNTHETIC_CONTEXTUAL_EOS_FORK_DIAGNOSTIC_NOT_ACCEPTED','fixtures':[run_phase6(s,repetitions=a.repetitions,arms=tuple(a.arms)) for s in a.seeds],
            'release_permitted':False,'G3_tested':False}
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    for s in result['fixtures']:
        print(s['seed'],[(k,v['training_updates'],v['reserve']['paired_free']['both_eventful'],v['reserve']['paired_free']['both_correct'],v['reserve']['historical_teacher']['both_opposite_signs']) for k,v in s['arms'].items()])


if __name__=='__main__':main()
