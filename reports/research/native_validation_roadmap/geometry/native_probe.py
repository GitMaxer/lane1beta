#!/usr/bin/env python3
"""Native SLL A→B online learning; detached grouped read-drift identification.

First actual free read only (empty prefix); no teacher-forced heldout data,
no transport, no replacement of the actual native output. Fit seed71 cloth
and lantern groups only; seed71 ribbon and seed72 all A cues never fit.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from procrustes import PairedRead,fit,select_pairs,contrast_bounds,geometry_drift,REL_TOL,ABS_TOL,SIGN_TOL
from tools.probes.native_full_vocab_retention import (LOCAL_ASSET_SHA, VOCAB_SIZE, panel, source_identity,
    verify_source_identity,check_vocab,free,rank_metrics,digest)
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.app.data import TokenizedDialogPair

PIN='4aa429014f4a06ddc96b5140081389e98d477b6b'
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
FIT_SEED=71
SEEDS=(71,72)


def plain(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def sha(x):return data_sha256(x)


@contextmanager
def observe_read(core,ids):
    name='_language_token_distribution';original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def observer(*args,**kwargs):
        prefix=list(args[1] if len(args)>1 else kwargs['prefix']);pos=int(args[2] if len(args)>2 else kwargs['pos'])
        tokens,logits,out,l5=original(*args,**kwargs)
        loop=core.spiking_language_loop;event=loop.last_spike_nonzero
        if tuple(tokens)!=ids or type(event) is not bool or not bool(torch.isfinite(logits).all()):
            raise RuntimeError('invalid native ordered vocabulary/event/logit observation')
        scores=logits.detach().cpu().clone();x=None;err=None
        if event:
            x=loop.decoder_input(loop.last_features).detach().cpu().clone()
            if x.ndim!=1 or not bool(torch.isfinite(x).all()) or not bool(x.norm()):raise RuntimeError('invalid native eventful decoder input')
            direct=x.to(loop.w_projector)@loop.w_projector
            err=float((direct-logits).abs().max())
            if not torch.allclose(direct,logits,atol=2e-6,rtol=2e-6):raise RuntimeError('native score not zero-bias W/read')
        rows.append(dict(position=pos,prefix=prefix,eventful=event,x=x,scores=scores,
                         read_sha=None if x is None else sha(x),score_sha=sha(scores),native_linear_error=err))
        return tokens,logits,out,l5
    setattr(core,name,observer)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def observed_free(core,case,ids,cache):
    before=digest(core)
    with observe_read(core,ids) as rows:
        raw=free(core,case,ids,cache,recovery=1,release=True,max_tokens=3)
    if digest(core)!=before:raise RuntimeError('native free evaluation did not restore exact owner')
    if not rows or rows[0]['position']!=0 or rows[0]['prefix']!=[] or len(rows)!=len(raw['full_rank']):raise RuntimeError('missing actual first read')
    for r,metric in zip(rows,raw['full_rank']):
        if r['eventful'] is not metric['eventful'] or r['prefix']!=metric['prefix'] or r['position']!=metric['position']:
            raise RuntimeError('read / actual behavior mismatch')
        if r['eventful'] and r['read_sha']!=metric['feature_sha256']:
            raise RuntimeError('read / native feature digest mismatch')
    return rows,raw


def all_competitor_bounds(model,y,w,target):
    """All 50,256 actual opponents, no candidate masks. Chunk for RAM."""
    low_min=float('inf');upper_min=float('inf');rival_low=None;pos=neg=unk=0
    for begin in range(0,w.shape[1],2048):
        end=min(begin+2048,w.shape[1]);ids=torch.arange(begin,end)
        cols=ids[ids!=target];contrast=w[:,target].double().unsqueeze(1)-w[:,cols].double()
        bounds=contrast_bounds(model,y,contrast)
        lows=bounds['lower'];ups=bounds['upper'];sign=bounds['sign']
        idx=int(lows.argmin());minimum=float(lows[idx]);
        if minimum<low_min:low_min=minimum;rival_low=int(cols[idx])
        upper_min=min(upper_min,float(ups.min()))
        pos+=int((sign==1).sum());neg+=int((sign==-1).sum());unk+=int((sign==0).sum())
    if pos+neg+unk!=w.shape[1]-1:raise RuntimeError('all-vocab contrast inventory mismatch')
    # Positive all lower bounds identify robust target win over every rival;
    # one negative upper bound identifies a definite losing competitor.
    return dict(competitors=pos+neg+unk,positive=pos,negative=neg,unidentified=unk,
                worst_lower=low_min,worst_lower_rival=rival_low,min_upper=upper_min,
                conditional_target_win=bool(unk==0 and neg==0),conditional_target_loss=bool(neg>0))


def compare_case(pair,case,pre_row,post_row,W,ids,color_ids,eos,model):
    out=dict(seed=pair.seed,key=pair.key,group=pair.group,split=pair.split,position=0,target=case.target,
             pre_event=pair.pre is not None,post_event=pair.post is not None)
    if pair.pre is None or pair.post is None:
        out.update(status='no_paired_event',interval_available=False)
        return out
    x,y=pair.pre,pair.post;old=pre_row['scores'];new=post_row['scores'];target=int(case.target)
    fixed_post=y@W
    if not torch.allclose(x@W,old,atol=2e-6,rtol=2e-6):raise RuntimeError('old W score mismatch after capture')
    g=geometry_drift(x.unsqueeze(0),y.unsqueeze(0));out['raw_geometry']=plain(g)
    out['actual_pre']=rank_metrics(old,ids,target,eventful=True,eos=eos)
    out['actual_post']=rank_metrics(new,ids,target,eventful=True,eos=eos)
    out['fixed_old_W_on_post_read']=rank_metrics(fixed_post,ids,target,eventful=True,eos=eos)
    pre_top=old.clone();pre_top[target]=-torch.inf;top=int(pre_top.argmax())
    rivals=list(dict.fromkeys([eos]+[v for v in color_ids.values() if v!=target]+[top]))
    out['prespecified_rivals']=[v for v in rivals if v!=top or v in [eos,*color_ids.values()]]
    out['empirical_pre_top_rival']=top
    contrasts=[]
    for rival in rivals:
        w=W[:,target].double()-W[:,rival].double()
        bounds=contrast_bounds(model,y,w)
        exact_old=float(old[target]-old[rival]);old_fixed=float(fixed_post[target]-fixed_post[rival]);actual_new=float(new[target]-new[rival])
        # Old native margin is not generally in a conditional completion
        # interval when true drift is not affine orthogonal.
        contrasts.append(dict(rival=rival,pre_contrast_vector=plain(w),native_bias=0.,
                              actual_pre_margin=exact_old,actual_post_margin=actual_new,
                              fixed_old_W_post_margin=old_fixed,**plain(bounds),
                              old_margin_in_envelope=bool(float(bounds['lower'])-1e-6<=exact_old<=float(bounds['upper'])+1e-6)))
    out['contrasts']=contrasts;out['all_vocab_bounds']=all_competitor_bounds(model,y,W,target)
    out['status']='complete_conditional';out['interval_available']=True
    return out


def run_seed(args,seed,emit,model,guard):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    core=ZiwagoPureSynapticDialogueOrganismV14(root=args.assets,workers=1,cpu_threads=1,seed=seed,
                    cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    try:
        cases,color_ids=panel(core,size='tiny');A=[c for c in cases if c.family=='A'];B=[c for c in cases if c.family=='B' and c.split=='train']
        A_train=[c for c in A if c.split=='train'];ids=tuple(range(VOCAB_SIZE));eos=core.eos_token_id
        if set(core._id_to_token_raw)!=set(ids):raise RuntimeError('not full public GPT2 BPE vocabulary')
        core.spiking_language_loop.ensure_tokens(ids);check_vocab(core,ids)
        initial=core.export_runtime_state();initial_sha=sha(initial)
        if digest(core)!=initial_sha:raise RuntimeError('initial runtime snapshot mismatch')
        def wave(cs,idx):
            guard()
            pairs=[TokenizedDialogPair('native_geometry_fixture',core.encode_text(c.prompt),[c.target],quality_reward_hint=1.) for c in cs]
            return core.train_wave_with_neuromodulator_reward(pairs,wave_idx=idx,training_modules=['spiking'])
        ra=wave(A_train,1);a_sha=digest(core);w=core.spiking_language_loop.w_projector.detach().clone()
        emit(dict(stage='training_A',seed=seed,report=ra,owner_sha=a_sha,W_sha=sha(w),geometry=list(w.shape),
                  train_cases=[plain(vars(c)) for c in A_train],B_cases=[plain(vars(c)) for c in B]))
        phase={}
        def observe(phase_name):
            out={}
            phase_sha=digest(core)
            with ExternalEvaluationBackupCache() as cache:
                for c in A:
                    guard();rows,raw=observed_free(core,c,ids,cache)
                    # No target influences the actual native free path. Capture
                    # all actual free positions, but fit only fixed first read.
                    serialized=[{k:plain(v) for k,v in r.items() if k!='scores'} for r in rows]
                    out[c.key]=(rows[0],raw)
                    emit(dict(stage='native_free_capture',seed=seed,phase=phase_name,case=vars(c),
                              actual=raw,actual_reads=serialized,exact_restore=True,owner_sha=phase_sha))
            if digest(core)!=phase_sha:raise RuntimeError('phase evaluation changed raw owner state')
            return out
        phase['pre']=observe('pre_B')
        acquired=[c.key for c in A if phase['pre'][c.key][1]['exact_eos']]
        # Continue prespecified geometry study even if A free acquisition is
        # absent; never label it retention efficacy.
        rb=wave(B,2);b_sha=digest(core);w_post=core.spiking_language_loop.w_projector
        delta_norm=0.;old_norm=0.
        for start in range(0,w.shape[1],2048):
            end=min(start+2048,w.shape[1]);delta_norm+=float((w_post[:,start:end].double()-w[:,start:end].double()).square().sum());old_norm+=float(w[:,start:end].double().square().sum())
        emit(dict(stage='training_B',seed=seed,report=rb,owner_sha=b_sha,W_sha=sha(w_post),W_drift_fro=delta_norm**.5,W_before_fro=old_norm**.5))
        phase['post']=observe('post_B')
        rows=[]
        for c in A:
            p=phase['pre'][c.key][0];q=phase['post'][c.key][0]
            split='fit' if seed==FIT_SEED and c.split=='train' else 'heldout'
            rows.append(PairedRead(seed,c.pair,c.key,0,p['x'],q['x'],split))
        if seed==FIT_SEED:
            try:model,missing=fit(rows,fit_seed=FIT_SEED)
            except ValueError as exc:
                emit(dict(stage='fit_abstain',seed=seed,reason=str(exc)));model=None
            if model is not None:
                emit(dict(stage='fit',seed=seed,rows=model.train_rows,groups=model.train_groups,rank=model.rank,dimension=len(model.means_pre),
                          cutoff=model.cutoff,singular_values=plain(model.singular),means_pre=plain(model.means_pre),means_post=plain(model.means_post),
                          U=plain(model.U),V=plain(model.V),missing_fit_rows=[r.key for r in missing],
                          fit_identified_component_residual_fro=model.fit_residual_fro,train_centered_pre_norm=model.train_centered_pre_norm,
                          train_centered_post_norm=model.train_centered_post_norm))
        paired=[r for r in rows if r.pre is not None and r.post is not None]
        # Including Gram for each full split but never fitting heldout.
        for split in ('fit','heldout'):
            included=[r for r in paired if r.split==split]
            if included:emit(dict(stage='raw_geometry_panel',seed=seed,split=split,keys=[r.key for r in included],
                                  metrics=plain(geometry_drift(torch.stack([r.pre for r in included]),torch.stack([r.post for r in included])))))
        for c,r in zip(A,rows):
            guard()
            if model is None:emit(dict(stage='evaluation',seed=seed,key=c.key,split=r.split,status='fit_unavailable',interval_available=False));continue
            result=compare_case(r,c,phase['pre'][c.key][0],phase['post'][c.key][0],w,ids,color_ids,eos,model)
            emit(dict(stage='evaluation',**result))
        after=[c.key for c in A if phase['post'][c.key][1]['exact_eos']]
        if digest(core)!=b_sha:raise RuntimeError('detached analysis modified native post owner')
        core.load_runtime_state(initial,remove_missing_attributes=True)
        if digest(core)!=initial_sha or sha(initial)!=initial_sha:raise RuntimeError('initial exact rollback failed')
        emit(dict(stage='seed_terminal',seed=seed,actual_A_updates=ra['spiking_token_updates'],actual_B_updates=rb['spiking_token_updates'],
                  acquired_exact_eos=acquired,post_exact_eos=after,acquired_denominator=len(acquired),
                  retained_count=len(set(acquired)&set(after)),retention_defined=bool(acquired),
                  paired_first_events=len(paired),unpaired_first_events=len(rows)-len(paired),initial_exact_restore=True,release_permitted=False))
        return model
    finally:core.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seconds',type=float,default=240.);args=p.parse_args()
    if args.output.exists():raise ValueError('refuse overwrite receipt')
    torch.set_num_threads(1);source=source_identity()
    head=source['source_checkout_sha']
    if head!=PIN and subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',PIN,head]).returncode:
        raise RuntimeError('not a descendant of pinned runtime')
    if source['runtime_source_sha256']!=RUNTIME or source['source_checkout_tracked_dirty'] is not False:raise RuntimeError('source/runtime pin mismatch')
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('procrustes.py'))}
    assets={name:hashlib.sha256((args.assets/'data/gpt2'/name).read_bytes()).hexdigest() for name in LOCAL_ASSET_SHA}
    if assets!=LOCAL_ASSET_SHA:raise RuntimeError('public asset pin mismatch')
    t0=time.monotonic()
    def emit(row):
        with args.output.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    def guard():
        if time.monotonic()-t0>args.max_seconds:raise TimeoutError('prespecified bounded geometry budget reached')
    emit(dict(stage='start',source=source,files=files,assets=assets,fit_seed=FIT_SEED,seeds=list(SEEDS),rank_rel_tol=REL_TOL,rank_abs_tol=ABS_TOL,
              sign_tol=SIGN_TOL,geometry=[4,256],vocabulary=VOCAB_SIZE,torch=str(torch.__version__),
              fit_split='seed71 train cloth+lantern first free reads only',
              heldout_split='seed71 ribbon entire family; seed72 all A families',release_permitted=False))
    model=None
    for seed in SEEDS:model=run_seed(args,seed,emit,model,guard)
    verify_source_identity(source,source_identity())
    if files!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('procrustes.py'))}:raise RuntimeError('probe source changed')
    emit(dict(stage='terminal',status='complete',elapsed_s=time.monotonic()-t0,release_permitted=False))

if __name__=='__main__':main()
