"""Tiny native context-separation frontier on the Phase VI all-legal anchor."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import tempfile
import numpy as np
import torch

from tools.probes.cam_native_phase6 import _build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import yoked_training_trial,plan_from_pilot,training_manifest
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_context_frontier import run_context_frontier


def run_phase7(seed,*,modes=('native','residual05','residual1','raw','cue_half','residual1_cue_half','late1','angle1'),swap_modes=('native','residual1'),repetitions=2):
    if type(seed) is not int or not 0<=seed<=2**32-1 or type(repetitions) is not int or not 1<=repetitions<=2:raise ValueError('Bounded tiny context experiment')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c,train,dev,reserve,decl=_build_forks(seed);modules=['spiking','dendritic','hippocampus'];cases=[];fork_indices=[]
        for rep in range(repetitions):
            for i,p in enumerate(list(train) if rep%2==0 else list(reversed(train))):
                k=len(cases)
                if (i+rep)%2==0:cases.extend((p.stop,p.go));fork_indices.append((k,k+1))
                else:cases.extend((p.go,p.stop));fork_indices.append((k+1,k))
        def make_pairs():return [TokenizedDialogPair('cam_phase6_train_synthetic',c.encode_text(x.prompt),c.encode_text(x.accepted[0]),2.5,split='train') for x in cases]
        manifest=training_manifest(make_pairs(),modules,1,'native');positions=tuple(p for x in make_pairs() for p in range(len(x.response_ids)+1))
        initial=c.export_runtime_state();pinned=data_sha256(initial);source=runtime_source_sha256();start=int(c.chemistry.tick)
        def restore():
            c.load_runtime_state(initial,remove_missing_attributes=True)
            if _identity(c)!=pinned or data_sha256(initial)!=pinned or int(c.chemistry.tick)!=start or runtime_source_sha256()!=source:raise RuntimeError('Exact initial context fixture not restored')
        try:
            with yoked_training_trial(c,mode='observe',positions=positions,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True) as pilot:
                c.train_wave_with_neuromodulator_reward(make_pairs(),wave_idx=1,training_modules=modules,mesh_recovery_extra_windows=1)
            plan=plan_from_pilot(pilot,manifest);restore();pairs=make_pairs();policy=ForkCreditPolicy(.5,.15,.5,True)
            with yoked_training_trial(c,mode='active',positions=positions,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True,plan=plan) as exposure, fork_training_trial(c,policy=policy,train_pairs=pairs,fork_indices=fork_indices,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True) as credit:
                trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=modules)
            if any(a['frame_tick_ids']!=b['frame_tick_ids'] for a,b in zip(pilot,exposure,strict=True)):raise ValueError('Native training did not match Phase VI plan')
            post=_identity(c);ticks=int(c.chemistry.tick)-start
            with tempfile.TemporaryDirectory(prefix='cam_phase7_') as d:
                path=Path(d)/'context.pt';receipt=save_trace_anchor(c,path)
                frontier=run_context_frontier(c,dev+reserve,anchor_path=path,anchor_receipt=receipt,disposable=True,modes=modes,swap_modes=swap_modes,max_tokens=5,max_physical_ticks=8192,max_seconds=300.)
            if _identity(c)!=post:raise RuntimeError('Context frontier changed trained receiver')
        finally:restore()
        return dict(seed=seed,source_sha256=source,initial_sha256=pinned,initial_restored=True,training_manifest=manifest,
                    training_physical_ticks=ticks,training_updates=trained['spiking_token_updates'],training_fork_credit=credit,
                    training_rows=exposure,frontier=frontier,phase6_dev_and_reserve_reused_for_exploration=True,
                    training_family_ids=[p.family_id for p in train],dev_family_ids=[p.family_id for p in dev],reserve_family_ids=[p.family_id for p in reserve],
                    G3_tested=False,release_permitted=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--repetitions',type=int,default=2)
    p.add_argument('--modes',nargs='+',default=['native','residual05','residual1','raw','cue_half','residual1_cue_half','late1','angle1']);p.add_argument('--swaps',nargs='*',default=['native','residual1']);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and 1–5 unique fixture seeds')
    report={'status':'TINY_SYNTHETIC_CONTEXT_FRONTIER_DIAGNOSTIC_NOT_ACCEPTED','fixtures':[run_phase7(s,modes=tuple(a.modes),swap_modes=tuple(a.swaps),repetitions=a.repetitions) for s in a.seeds],
            'G3_tested':False,'release_permitted':False}
    with a.out.open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    for f in report['fixtures']:print(f['seed'],[(k,v['paired_free']['both_eventful'],v['paired_free']['both_correct'],v['paired_free']['onset_identical_query_pairs']) for k,v in f['frontier']['free_arms'].items()])


if __name__=='__main__':main()
