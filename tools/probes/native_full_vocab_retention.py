#!/usr/bin/env python3
"""Native lexical/role acquisition and retention with all registered BPE competitors.

A disposable CPU experiment: fresh stock Flat/Coincidence SLL, real public
GPT-2 BPE/VSA, no private checkpoint, no external inference decoder. Only W
changes between fits. Explicitly separates a centered-ridge all-column
baseline (unseen columns collapse to a common weight) from a full-vocabulary
CE fit that freezes every unsupported initialized competitor byte-for-byte.
Both use the exact same train-only physical capture. All free responses use
the original greedy native decoder; teacher prefixes exist only in capture.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.evaluation.native_generation_probe import (
    GenerationCase, _validate_observed_rollout,
    score_raw_generation, _same_receipt)
from ziwago.cognition.language.eos_objective import native_eos_row

BASE='fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267'
BASELINE_LEDGER='3b8810a1eb2a20eb20a47c079d51002cf7a83913'
VOCAB_SIZE=50257
COLORS={'A':('green','yellow'),'B':('orange','purple')}
LOCAL_ASSET_SHA={
    'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
    'merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}


def source_identity(root=ROOT):
    """Report the actual checkout separately from the historical reference.

    A source archive has no Git commit to attest. Never substitute BASE for
    an unavailable or unrelated Git checkout; runtime and diagnostic bytes
    are independently hashed even in that case.
    """
    root=Path(root).resolve()
    checkout=None;tracked_dirty=None
    def git(*args):
        return subprocess.run(['git','-C',str(root),*args],capture_output=True,
                              text=True,check=True,timeout=5).stdout.strip()
    try:
        if Path(git('rev-parse','--show-toplevel')).resolve()==root:
            candidate=git('rev-parse','--verify','HEAD')
            if re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})',candidate):
                checkout=candidate
                try:tracked_dirty=bool(git('status','--porcelain','--untracked-files=no'))
                except (OSError,subprocess.SubprocessError):pass
    except (OSError,subprocess.SubprocessError):
        pass
    return {'source_schema':'lane1.native_checkout_identity.v2',
            'reference_main':BASE,'source_checkout_sha':checkout,
            'source_checkout_tracked_dirty':tracked_dirty,
            'runtime_source_sha256':runtime_source_sha256(),
            'diagnostic_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def verify_source_identity(before,after):
    """Pin commit (if observed), native source and diagnostic source at terminal."""
    for key in ('reference_main','source_checkout_sha','runtime_source_sha256','diagnostic_source_sha256'):
        if before[key]!=after[key]:
            raise RuntimeError('source identity changed during diagnostic: '+key)
    return True

@dataclass(frozen=True)
class Case:
    key:str
    family:str
    split:str
    contrast:str
    prompt:str
    target:int
    color:str
    pair:str
    assignment:int
    role:int


def panel(core, *, size='tiny'):
    """Historical lexical A/B and balanced same-scene role/assignment controls.

    Every role quadruple has fixed object IDs, both opposing questions and
    both assignments. Train and heldout object families never overlap.
    """
    if size not in ('tiny','historical'):raise ValueError('unknown panel')
    colors={s:core.encode_text(s) for cs in COLORS.values() for s in cs}
    if not all(len(v)==1 for v in colors.values()) or len({v[0] for v in colors.values()})!=4:
        raise ValueError('expected four distinct single BPE colors')
    ids={k:v[0] for k,v in colors.items()}
    templates={
        'A':{'train':['The cloth is {color}. Name its color.','A {color} lantern glows. Which color is it?','The paint is {color}. Report the color.'],
             'heldout':['A {color} ribbon flutters. State its color.','The glass is {color}. Which color is shown?']},
        'B':{'train':['The bead is {color}. Name its color.','A {color} banner hangs. Which color is it?','The tile is {color}. Report the color.'],
             'heldout':['A {color} kite flies. State its color.','The shell is {color}. Which color is shown?']}}
    cases=[]
    for family,sp in templates.items():
        for split,ts in sp.items():
            n=len(ts) if size=='historical' else (2 if split=='train' else 1)
            for i,t in enumerate(ts[:n]):
                for color in COLORS[family]:
                    cases.append(Case(f'{family}-{split}-{i}-{color}',family,split,'lexical',
                        t.format(color=color),ids[color],color,f'{family}-{split}-{i}',-1,-1))
    # Each role family has identical bag within an assignment swap and an
    # identical scene for the opposing question pair. No answer lookup.
    objects={'train': [('lantern','basket'),('candle','bottle')],
             'heldout':[('blanket','window'),('ticket','jacket')]}
    for split,pairs in objects.items():
        for i,(left,right) in enumerate(pairs[:(1 if size=='tiny' else 2)]):
            cc=COLORS['A' if i==0 else 'B']
            for ass in (0,1):
                for role in (0,1):
                    a,b=cc if ass==0 else cc[::-1]
                    obj=(left,right)[role]; color=(a,b)[role]
                    prompt=(f'The {left} is {a} and the {right} is {b}. Which color is the {obj}?'
                            if split=='train' else
                            f'The {left} is {a} and the {right} is {b}. State the color of the {obj}.')
                    pair=f'R-{split}-{i}'
                    cases.append(Case(f'{pair}-{ass}-{role}','R',split,'role',prompt,ids[color],
                                      color,pair,ass,role))
    if len({c.key for c in cases})!=len(cases) or len({tuple(core.encode_text(c.prompt)) for c in cases})!=len(cases):
        raise ValueError('duplicate actual prompt or receipt identity')
    train={c.pair for c in cases if c.split=='train'}
    heldout={c.pair for c in cases if c.split=='heldout'}
    if train&heldout:raise ValueError('train/heldout family leakage')
    return cases, ids


def digest(core, omit_W=False):
    return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}),
                      omit_paths=[('spiking_language_loop','w_projector')] if omit_W else ())


def check_vocab(core, ids):
    loop=core.spiking_language_loop
    if tuple(loop.token_ids)!=tuple(ids) or loop.w_projector.shape!=(loop.d_features,len(ids)):
        raise RuntimeError('native registered vocabulary/order changed')


def generation(core,prompt,*,recovery,release,max_tokens,query_mode="native"):
    # No target, role annotations, whitelist, or hidden teacher is passed.
    return core.pure_neural_generate_response(prompt,max_tokens=max_tokens,use_ngrams=False,
          beam_width=1,branch_factor=1,mesh_recovery_extra_windows=recovery,
          release_adaptation=release,
          **({"query_preparation_mode":query_mode} if query_mode!="native" else {}))


def rank_metrics(scores,ids,target,*,eventful,eos):
    if list(ids)!=list(dict.fromkeys(ids)) or scores.shape!=(len(ids),) or not bool(torch.isfinite(scores).all()):
        raise RuntimeError('not full ordered finite vocabulary')
    if not eventful:return {'eventful':False,'target':target,'rank':None,'nll':None,'margin':None}
    values=scores.detach().double()
    top_idx=int(scores.argmax())
    top_two=values.topk(2).values
    d={'eventful':True,'target':target,'winner':int(ids[top_idx]),
       'winner_is_eos':int(ids[top_idx])==eos,'top2_margin':float(top_two[0]-top_two[1])}
    if target is None:
        return {**d,'rank':None,'worst_rank':None,'margin':None,'nll':None}
    col=ids.index(target)
    target_value=values[col]
    competitor=max(float(values[:col].max()) if col else -math.inf,
                   float(values[col+1:].max()) if col+1<len(ids) else -math.inf)
    return {**d,'rank':1+int((values>target_value).sum()),
            'worst_rank':int((values>=target_value).sum()),'target_score':float(target_value),
            'margin':float(target_value)-competitor,
            'nll':float(torch.logsumexp(values,0)-target_value)}


@contextmanager
def observe_windows(core):
    """Observe every actual Integrated.present subwindow, without altering it.

    Stock recovery with language_full_window=False returns only the final
    window to SLL. Preserve that decoder-visible suffix and separately record
    all preceding physical frames, not inferred or fabricated frames.
    """
    life=core._require_life();name='present';original=getattr(life,name)
    had=name in vars(life);prior=vars(life).get(name);rows=[]
    @wraps(original)
    def observer(*args,**kwargs):
        start=int(core.chemistry.tick)
        out=original(*args,**kwargs)
        end=int(core.chemistry.tick)
        frames=getattr(out,'zone_event_frames',None)
        if not isinstance(frames,(list,tuple)) or not frames:
            raise RuntimeError('missing actual window frames')
        frame_ticks=[f.tick_id for f in frames]
        if frame_ticks!=list(range(start+1,end+1)):
            raise RuntimeError('noncontiguous actual window frames')
        masks=[core.spiking_language_loop._final_zonal_source_mask(f) for f in frames
               if getattr(f,'mesh_activity',None) is not None]
        event=any(bool(m.any()) for m in masks if isinstance(m,torch.Tensor))
        rows.append(dict(tick_before=start,tick_after=end,frame_ticks=frame_ticks,
                         final_zonal_event=event,actual_ticks=end-start))
        return out
    setattr(life,name,observer)
    try:yield rows
    finally:
        if had:setattr(life,name,prior)
        else:delattr(life,name)


def verify_window_receipt(core,out,windows,start,end,recovery):
    if (not windows or len(windows)>recovery+1 or windows[0]['tick_before']!=start
            or windows[-1]['tick_after']!=end
            or any(a['tick_after']!=b['tick_before'] for a,b in zip(windows,windows[1:]))):
        raise RuntimeError('actual native subwindow clock/limit mismatch')
    frames=[f.tick_id for f in out.zone_event_frames]
    physical=[t for w in windows for t in w['frame_ticks']]
    if physical!=list(range(start+1,end+1)):
        raise RuntimeError('actual physical distribution frames not contiguous')
    expected=physical if core.life.cfg.language_full_window else windows[-1]['frame_ticks']
    if frames!=expected:
        raise RuntimeError('native decoder-visible frame suffix differs from actual windows')
    if recovery:
        dwell=getattr(out,'dwell_telemetry',{})
        reported=[dict(window=i,actual_ticks=w['actual_ticks'],final_zonal_event=w['final_zonal_event'])
                  for i,w in enumerate(windows)]
        if (dwell.get('recovery_windows')!=reported
                or dwell.get('recovery_extra_windows_used')!=len(windows)-1
                or dwell.get('recovery_total_ticks')!=end-start):
            raise RuntimeError('recovery telemetry differs from actual window observation')
    return frames,physical


@contextmanager
def observe_rank(core,case,ids,recovery,*,cue=None):
    name='_language_token_distribution';original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[];receipts=[]
    expected=[case.target,core.eos_token_id]
    vocabulary_sha=data_sha256(list(ids))
    @wraps(original)
    def observer(*args,**kwargs):
        prefix=list(args[1] if len(args)>1 else kwargs['prefix'])
        position=int(args[2] if len(args)>2 else kwargs['pos'])
        if cue is not None and position==0:
            q=args[0] if args else kwargs["q_vec"]
            cue["first_query"]=q.detach().cpu().tolist()
        start=int(core.chemistry.tick)
        with observe_windows(core) as windows:
            tokens,logits,out,l5=original(*args,**kwargs)
        end=int(core.chemistry.tick)
        if tokens!=list(ids):raise RuntimeError('not full ordered native score vector')
        frames,physical=verify_window_receipt(core,out,windows,start,end,recovery)
        event=core.spiking_language_loop.last_spike_nonzero
        status='decoder_event_available' if event else 'no_mesh_event'
        ledger=core.last_token_evidence_trace[-1]
        if (type(event) is not bool or ledger.get('decision_status')!=status
                or ledger.get('mesh_event_available') is not event
                or not _same_receipt(ledger.get('position'),position)
                or not _same_receipt(ledger.get('prefix'),prefix)
                or logits.shape!=(len(ids),) or not bool(torch.isfinite(logits).all())):
            raise RuntimeError('native distribution status/position/score mismatch')
        raw=native_eos_row(tokens,logits,core.eos_token_id,eventful=event)
        winner=raw['winner_token_id'] if event else int(tokens[int(logits.argmax())])
        if not _same_receipt(ledger.get('argmax_token_id'),winner):
            raise RuntimeError('native ledger disagrees with observed winner')
        ledger['raw_eos']=raw
        receipts.append(dict(position=position,prefix=prefix,tick_before=start,tick_after=end,
            frame_ticks=frames,physical_frame_ticks=physical,windows=windows,eventful=event,
            status=status,vocabulary=len(ids),vocabulary_sha256=vocabulary_sha,argmax=winner,raw_eos=dict(raw)))
        target=expected[position] if position<len(expected) and prefix==expected[:position] else None
        row=rank_metrics(logits,tokens,target,eventful=event,eos=core.eos_token_id)
        row.update(position=position,prefix=prefix,full_vocabulary_count=len(tokens),feature_sha256=data_sha256(
            core.spiking_language_loop.decoder_input(core.spiking_language_loop.last_features)))
        rows.append(row)
        return tokens,logits,out,l5
    setattr(core,name,observer)
    try:yield rows,receipts
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def verify_recovered_rollout(core, case, result, receipts, *, start_tick, end_tick,
                            max_tokens,recovery,release):
    """Match strict native observer while explicitly admitting declared recovery.

    The canonical stock verifier rejects any recovery/release. This companion
    checks actual returned raw calls, commits, clocks and requested policy
    without modifying or substituting the observed result.
    """
    if not recovery and not release:
        return _validate_observed_rollout(core,case,result,receipts,start_tick=start_tick,
                                          end_tick=end_tick,max_tokens=max_tokens)
    trace=result.get('token_evidence_trace')
    limit=min(max_tokens,core.dendritic_plateau_readout.max_pos)
    if (not isinstance(trace,list) or not receipts or len(trace)!=len(receipts)
            or len(receipts)>limit or result.get('stimulus')!=case.prompt
            or data_sha256(list(core.spiking_language_loop.token_ids))!=receipts[0]['vocabulary_sha256']
            or not _same_receipt(core.eos_token_id,receipts[0]['raw_eos']['eos_token_id'])
            or not _same_receipt(result.get('episode_chain_segments_generated'),1)
            or not _same_receipt(result.get('episode_chain_sentences_generated'),1)
            or result.get('legacy_ngram_request',{}).get('requested') is not False):
        raise RuntimeError('invalid native one-path policy')
    report=result.get('mesh_recovery',{})
    windows=report.get('extra_windows_used'); extra_ticks=report.get('extra_ticks_used')
    if (report.get('enabled') is not bool(recovery)
            or not _same_receipt(report.get('extra_windows_per_silent_token_cap'),recovery)
            or type(windows) is not int or not 0<=windows<=recovery*len(receipts)
            or type(extra_ticks) is not int or not 0<=extra_ticks<=end_tick-start_tick
            or report.get('executed') is not bool(windows) or bool(extra_ticks)!=bool(windows)
            or windows!=sum(len(r['windows'])-1 for r in receipts)
            or extra_ticks!=sum(sum(w['actual_ticks'] for w in r['windows'][1:]) for r in receipts)
            or result.get('cortical_fast_adaptation_release',{}).get('applied') is not release):
        raise RuntimeError('unexpected recovery or fast adaptation receipt')
    selected=[];surface=[];prev=start_tick;distribution_ticks=0;terminal=None
    for i,(row,rec) in enumerate(zip(trace,receipts)):
        if not isinstance(row,dict) or terminal is not None or rec['tick_before']<prev or rec['tick_after']>end_tick:
            raise RuntimeError('native terminal/physical receipt mismatch')
        prev=rec['tick_after'];distribution_ticks+=rec['tick_after']-rec['tick_before']
        ledger_frames=row.get('mesh_event_frames')
        expected={'position':i,'prefix':selected,'mesh_event_available':rec['eventful'],
            'decision_status':rec['status'],'candidate_count':rec['vocabulary'],
            'learned_vocabulary_count':rec['vocabulary'],'argmax_token_id':rec['argmax'],'raw_eos':rec['raw_eos']}
        if (rec['position']!=i or not _same_receipt(rec['prefix'],selected)
                or not _same_receipt({k:row.get(k) for k in expected},expected)
                or not isinstance(ledger_frames,list)
                or not _same_receipt([f.get('tick_id') for f in ledger_frames],rec['frame_ticks'])):
            raise RuntimeError('native ledger disagrees with observed full vocabulary call')
        if rec['eventful']:
            token=rec['argmax'];new_surface=[] if token==core.eos_token_id else [token]
            decision=dict(status='selected_by_search',selected_token_id=token,
                          branch_token_ids=selected+[token],surface_token_ids=new_surface,committed=True)
            selected.append(token);surface.extend(new_surface)
            if token==core.eos_token_id:terminal='learned_eos'
        else:
            decision=dict(status='no_mesh_event',selected_token_id=None,
                        branch_token_ids=list(selected),surface_token_ids=[],committed=False)
            terminal='no_mesh_event'
        if not _same_receipt(row.get('decision'),decision):raise RuntimeError('native commit differs from observation')
    if terminal is None:
        if len(receipts)!=limit:raise RuntimeError('unexpected early native stop')
        terminal='token_budget'
    if (not _same_receipt(result.get('selected_decoder_decision_token_ids'),selected)
            or not _same_receipt(result.get('selected_surface_token_ids'),surface)
            or not _same_receipt(result.get('generated_tokens_count'),len(surface))
            or result.get('generation_finish_reason')!=terminal
            or not _same_receipt(result.get('segment_finish_reasons'),[terminal])
            or result.get('stopped_by_learned_eos') is not (terminal=='learned_eos')
            or result.get('eos_selected') is not (terminal=='learned_eos')
            or result.get('pure_weight_generated_response')!=core.decode_tokens(surface).strip()
            or distribution_ticks>end_tick-start_tick or extra_ticks>distribution_ticks):
        raise RuntimeError('native surface/termination differs from observed receipt')
    return {'native_surface_verified':True,'observed_receipt_sha256':data_sha256(receipts),
        'observed_vocab_order_sha256':receipts[0]['vocabulary_sha256'],
        'observed_distribution_ticks':distribution_ticks,'declared_recovery':dict(report)}


@torch.no_grad()
def free(core,case,ids,cache,*,recovery,release,max_tokens,query_mode="native",record_cue=False):
    before=int(core.chemistry.tick)
    reference=GenerationCase(case.key,case.pair,case.prompt,(case.color,))
    with core.evaluation_context(external_backup_cache=cache):
        cue={} if record_cue else None
        with observe_rank(core,case,ids,recovery,cue=cue) as (ranks,receipts):
            gen=generation(core,case.prompt,recovery=recovery,release=release,max_tokens=max_tokens,
                           query_mode=query_mode)
        end=int(core.chemistry.tick)
        verified=verify_recovered_rollout(core,reference,gen,receipts,start_tick=before,end_tick=end,
                                         max_tokens=max_tokens,recovery=recovery,release=release)
        raw=score_raw_generation(reference,gen,eos_token_id=core.eos_token_id,physical_ticks=end-before,
                              max_tokens=max_tokens,expected_vocab_count=len(ids))
        raw.update(verified)
        if len(ranks)!=len(receipts):raise RuntimeError('rank observer count mismatch')
        for metric,receipt in zip(ranks,receipts):
            if (metric['eventful'] is not receipt['eventful'] or metric['prefix']!=receipt['prefix']
                    or (metric['eventful'] and metric['winner']!=receipt['argmax'])):
                raise RuntimeError('observed rank disagrees with native call')
            metric.update(tick_before=receipt['tick_before'],tick_after=receipt['tick_after'],
                          frame_ticks=receipt['frame_ticks'],physical_frame_ticks=receipt['physical_frame_ticks'],
                          observed_windows=receipt['windows'])
        if record_cue:
            if gen.get("query_preparation_mode")!=query_mode or "first_query" not in cue:
                raise RuntimeError("Missing query mode or physical decoder cue")
            raw.update(**cue,query_mode=query_mode,successor_trace=gen.get("successor_trace"),
                       swr_consolidated=gen["swr_consolidated_into_nmda_matrix"])
        actual=raw['decision_ids']
        raw.update(family=case.family,split=case.split,contrast=case.contrast,pair=case.pair,
                   assignment=case.assignment,role=case.role,target=case.target,
                   first_correct=bool(actual and actual[0]==case.target),
                   exact_eos=actual==[case.target,core.eos_token_id] and raw['learned_eos'] and not raw['eventless_decisions'],
                   full_rank=ranks)
    if core.chemistry.tick!=before:raise RuntimeError('clock did not roll back')
    return raw


@contextmanager
def first_prefill(core):
    """Capture actual public first distribution before any target is consumed."""
    name='_language_token_distribution';original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def observer(*args,**kwargs):
        q=args[0] if args else kwargs.get('q_vec')
        prefix=args[1] if len(args)>1 else kwargs.get('prefix')
        position=args[2] if len(args)>2 else kwargs.get('pos')
        if rows or not isinstance(q,torch.Tensor) or prefix!=[] or position!=0:
            raise RuntimeError('not actual native first prefill')
        snap=core.export_runtime_state(reuse_tensors=True,versions={})
        q=q.detach().clone()
        pin=data_sha256({'q':q,'snapshot':snap})
        tokens,logits,out,l5=original(*args,**kwargs)
        read=core.spiking_language_loop.decoder_input(core.spiking_language_loop.last_features).detach().cpu().clone()
        rows.append((q,snap,pin,read,core.spiking_language_loop.last_spike_nonzero))
        return tokens,logits,out,l5
    setattr(core,name,observer)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


@torch.no_grad()
def capture(core,case,ids,cache,*,recovery,release,query_mode="native"):
    if case.split!='train':raise ValueError('heldout capture forbidden')
    start=int(core.chemistry.tick);features=[];labels=[];metrics=[]
    with core.evaluation_context(external_backup_cache=cache):
        with first_prefill(core) as prefill:
            result=generation(core,case.prompt,recovery=recovery,release=release,max_tokens=1,
                              query_mode=query_mode)
        scout_ticks=int(core.chemistry.tick)-start
        if len(prefill)!=1 or result.get('generation_route')!='beam_decoder' or result.get('main_beam_entered') is not True:
            raise RuntimeError('native prefill missing')
        q,snap,pin,read,event=prefill[0]
        if data_sha256({'q':q,'snapshot':snap})!=pin:raise RuntimeError('prefill snapshot changed')
        core.load_runtime_state(snap,remove_missing_attributes=True)
        if not torch.equal(torch.get_rng_state(),snap['rng']['torch']):raise RuntimeError('native prefill RNG mismatch')
        expected=[case.target,core.eos_token_id]
        for pos,target in enumerate(expected):
            before=int(core.chemistry.tick)
            with observe_windows(core) as windows:
                tokens,logits,out,_=core._language_token_distribution(q,expected[:pos],pos,
                                  use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=recovery)
            loop=core.spiking_language_loop;end=int(core.chemistry.tick)
            frames,physical=verify_window_receipt(core,out,windows,before,end,recovery)
            if tokens!=list(ids) or not frames:
                raise RuntimeError('teacher full ordered vocabulary or frames mismatch')
            has_event=loop.last_spike_nonzero
            x=loop.decoder_input(loop.last_features).detach().cpu().clone()
            if pos==0 and (not torch.equal(x,read) or has_event!=event):
                raise RuntimeError('teacher first native event differs from free prefill')
            m=rank_metrics(logits,tokens,target,eventful=has_event,eos=core.eos_token_id)
            m.update(position=pos,frame_ticks=frames,physical_frame_ticks=physical,observed_windows=windows,feature_sha256=data_sha256(x))
            metrics.append(m)
            if has_event:
                # The native Mesh readout is the raw linear score vector.
                # Attest the detached physical feature has the same coordinates.
                direct=(x.to(loop.w_projector)@loop.w_projector).to(logits)
                linear_error=float((direct-logits).abs().max())
                if not torch.allclose(direct,logits,atol=2e-6,rtol=2e-6):
                    raise RuntimeError('captured native linear readout mismatch')
                m['native_linear_max_abs_error']=linear_error
                if x.ndim!=1 or not bool(torch.isfinite(x).all()) or not bool(x.norm()):
                    raise RuntimeError('invalid physical training representation')
                features.append(x);labels.append(target)
        end=int(core.chemistry.tick)
    if core.chemistry.tick!=start:raise RuntimeError('training clock did not roll back')
    return features,labels,{'key':case.key,'family':case.family,'split':'train','prefill_sha256':pin,
                            **({"successor_trace":result["successor_trace"]}
                               if "successor_trace" in result else {}),
                            'physical_ticks':end-start+scout_ticks,'teacher_path_ticks':end-start,
                            'scout_discarded_ticks':scout_ticks,'positions':metrics}


def training_arrays(captures):
    if (not captures or any(r[2]['split']!='train' or len(r[0])!=len(r[1]) for r in captures)
            or len({r[2]['key'] for r in captures})!=len(captures)):
        raise ValueError('unique training-only receipts required')
    for xs,ys,receipt in captures:
        eventful=[p for p in receipt['positions'] if p['eventful']]
        if len(eventful)!=len(xs) or any(m['target']!=y or m['feature_sha256']!=data_sha256(x)
                                       for x,y,m in zip(xs,ys,eventful)):
            raise ValueError('training features/targets disagree with event receipt')
    features=[x for q in captures for x in q[0]]
    labels=[y for q in captures for y in q[1]]
    if not features:raise ValueError('no eventful teaching data')
    return torch.stack(features),tuple(labels)


def fit_matrices(x,labels,ids):
    if x.ndim!=2 or len(x)!=len(labels) or not len(x) or not bool(torch.isfinite(x).all()):
        raise ValueError('invalid physical training matrix')
    if any(t not in ids for t in labels):raise ValueError('unknown label')
    active=tuple(sorted(set(labels),key=ids.index))
    cols=torch.tensor([ids.index(t) for t in active],dtype=torch.long)
    gold=torch.tensor([active.index(y) for y in labels],dtype=torch.long)
    return x.double(),cols,gold,active


@torch.no_grad()
def centered_ridge(anchor,x,labels,ids,*,ridge=.1):
    """Native centered Ridge algebra with a folded shared absent column.

    This equals the native LocalProjector objective. No output mask is used,
    but all unsupported initialized weights are replaced by the common mean.
    """
    xx,cols,gold,active=fit_matrices(x,labels,ids)
    gram=xx.T@xx;gram.diagonal().add_(ridge)
    cross=torch.zeros((x.shape[1],len(active)),dtype=torch.float64)
    cross.index_add_(1,gold,xx.T)
    mean=cross.sum(dim=1,keepdim=True)/len(ids)
    factor=torch.linalg.cholesky(gram)
    common=torch.cholesky_solve(-mean,factor).to(anchor)
    fit=torch.cholesky_solve(cross-mean,factor).to(anchor)
    out=common.expand(-1,len(ids)).clone();out[:,cols]=fit
    if not bool(torch.isfinite(out).all()):raise ValueError('nonfinite Ridge')
    return out,active,{'objective':'native_centered_ridge_folded','ridge':ridge,'unsupported_collapsed':True,
                       'all_columns_present':len(ids)}


@torch.no_grad()
def frozen_competitor_fit(anchor,x,labels,ids,*,ridge=.1,max_iter=40,block=1024):
    """Fit supervised W columns to the exact full-vocab CE, frozen competitors.

    All unobserved initialized columns remain byte-identical. Their fixed
    log-sum-exp appears in *every* objective row. No shortlist at inference.
    Only this detached train-only objective is optimized, not cortical state.
    """
    xx,cols,gold,active=fit_matrices(x,labels,ids)
    if anchor.shape!=(xx.shape[1],len(ids)) or anchor.device.type!='cpu':
        raise ValueError('invalid CPU native anchor')
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    fixed_lse=torch.full((len(xx),),-torch.inf,dtype=torch.float64)
    for start in range(0,len(ids),block):
        stop=min(start+block,len(ids));mask=absent[start:stop]
        if bool(mask.any()):
            z=xx@anchor[:,start:stop][:,mask].double()
            fixed_lse=torch.logaddexp(fixed_lse,torch.logsumexp(z,dim=1))
    initial=anchor[:,cols].double()
    with torch.enable_grad():
        w=initial.clone().requires_grad_()
        optimizer=torch.optim.LBFGS([w],max_iter=max_iter,max_eval=max_iter*2,
                                    tolerance_grad=1e-8,tolerance_change=1e-10,
                                    line_search_fn='strong_wolfe')
        calls=0
        def objective(v):
            z=xx@v
            loss=(torch.logaddexp(torch.logsumexp(z,dim=1),fixed_lse)-z.gather(1,gold[:,None]).flatten()).sum()
            return loss+.5*ridge*(v-initial).square().sum()
        def closure():
            nonlocal calls
            optimizer.zero_grad();loss=objective(w)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite fit')
            loss.backward();calls+=1
            if not torch.isfinite(w.grad).all():raise RuntimeError('nonfinite fit gradient')
            return loss
        loss_before=float(objective(w).detach());optimizer.step(closure)
        loss_after=float(objective(w).detach())
        if not math.isfinite(loss_after) or loss_after>loss_before+1e-9:raise RuntimeError('fit loss regression')
        result=w.detach().to(anchor)
    out=anchor.clone();out[:,cols]=result
    for start in range(0,len(ids),block):
        stop=min(start+block,len(ids));mask=absent[start:stop]
        if bool(mask.any()) and not torch.equal(out[:,start:stop][:,mask],anchor[:,start:stop][:,mask]):
            raise RuntimeError('unsupported native competitor mutated')
    return out,active,{'objective':'full_vocab_cross_entropy_frozen_unsupported','ridge':ridge,
        'max_iter':max_iter,'objective_calls':calls,'loss_before':loss_before,'loss_after':loss_after,
        'unsupported_columns_preserved':int(absent.sum()),'all_columns_present':len(ids),
        'max_active_norm_before':float(initial.norm(dim=0).max()),
        'max_active_norm_after':float(result.norm(dim=0).max()),
        'max_active_delta_norm':float((result.double()-initial).norm(dim=0).max())}


@torch.no_grad()
def project_supported_to_source_norm(anchor,w,active,ids,*,block=1024):
    """Diagnostic: project fitted supported directions onto their source norms.

    This is not a new inference rule. The returned full W is evaluated through
    the actual native decoder; unsupported initialized weights remain exact.
    """
    if anchor.shape!=w.shape or anchor.device.type!='cpu' or not active:
        raise ValueError('invalid native projection')
    cols=torch.tensor([ids.index(t) for t in active],dtype=torch.long)
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    for start in range(0,len(ids),block):
        stop=min(start+block,len(ids));m=absent[start:stop]
        if bool(m.any()) and not torch.equal(w[:,start:stop][:,m],anchor[:,start:stop][:,m]):
            raise ValueError('unbound unsupported column')
    radius=anchor[:,cols].double().norm(dim=0,keepdim=True);norm=w[:,cols].double().norm(dim=0,keepdim=True)
    if not bool(torch.isfinite(norm).all() and (norm>0).all() and (radius>0).all()):
        raise ValueError('zero or nonfinite supported norm')
    out=anchor.clone()
    out[:,cols]=(w[:,cols].double()*radius/norm).to(anchor)
    error=float((out[:,cols].double().norm(dim=0)-radius.flatten()).abs().max())
    if error>2e-6:raise RuntimeError('source norm projection mismatch')
    return out,{'objective':'postfit_supported_projection_to_source_norm',
                'unsupported_columns_preserved':int(absent.sum()),'max_norm_error':error,
                'max_active_norm_after':float(out[:,cols].norm(dim=0).max())}


@torch.no_grad()
def sphere_competitor_fit(anchor,x,labels,ids,*,ridge=.1,max_iter=40,block=1024,eos_id=None,eos_weight=1.,joint_margin=None):
    """Bounded projected-gradient CE on each observed column's source sphere.

    Each step uses the full-vocabulary objective, with exact fixed competitor
    log-sum-exp and no observation from heldout prompts. The native source norm
    is the sphere radius. Backtracking never accepts increased training loss.
    """
    xx,cols,gold,active=fit_matrices(x,labels,ids)
    if anchor.shape!=(xx.shape[1],len(ids)) or anchor.device.type!='cpu':
        raise ValueError('invalid CPU native anchor')
    absent=torch.ones(len(ids),dtype=torch.bool);absent[cols]=False
    fixed_lse=torch.full((len(xx),),-torch.inf,dtype=torch.float64)
    fixed_max=torch.full_like(fixed_lse,-torch.inf)
    if joint_margin is not None and (not math.isfinite(joint_margin) or joint_margin<=0 or eos_id not in active
                                     or not any(y!=eos_id for y in labels) or eos_weight!=1.):
        raise ValueError('invalid joint raw EOS margin')
    eos_col=active.index(eos_id) if joint_margin is not None else -1
    stop_rows=gold==eos_col
    for start in range(0,len(ids),block):
        stop=min(start+block,len(ids));mask=absent[start:stop]
        if bool(mask.any()):
            z=xx@anchor[:,start:stop][:,mask].double()
            fixed_lse=torch.logaddexp(fixed_lse,torch.logsumexp(z,dim=1))
            if joint_margin is not None:fixed_max=torch.maximum(fixed_max,z.max(dim=1).values)
    if not math.isfinite(eos_weight) or eos_weight<=0 or (eos_weight!=1. and eos_id not in active):
        raise ValueError('invalid supervised EOS weight')
    weights=None if eos_weight==1. else torch.tensor([eos_weight if t==eos_id else 1. for t in labels],dtype=torch.float64)
    initial=anchor[:,cols].double()
    radius=initial.norm(dim=0,keepdim=True)
    if not bool(torch.isfinite(radius).all() and (radius>0).all()):raise ValueError('invalid source sphere')
    def objective(v):
        z=xx@v
        terms=torch.logaddexp(torch.logsumexp(z,dim=1),fixed_lse)-z.gather(1,gold[:,None]).flatten()
        loss=terms.sum() if weights is None else (weights*terms).sum()
        if joint_margin is not None:
            # EOS is supported, so fixed competitors are all non-EOS.
            active_non_eos=torch.cat((z[:,:eos_col],z[:,eos_col+1:]),dim=1).max(dim=1).values
            stop_margin=z[:,eos_col]-torch.maximum(fixed_max,active_non_eos)
            continue_margin=z.gather(1,gold[:,None]).flatten()-z[:,eos_col]
            raw_margin=torch.where(stop_rows,stop_margin,continue_margin)
            loss=loss+torch.relu(joint_margin-raw_margin).sum()
        return loss+.5*ridge*(v-initial).square().sum()
    w=initial.clone();loss_before=float(objective(w));current=loss_before;accepted=0;calls=1
    reason='iteration_cap'
    for _ in range(max_iter):
        with torch.enable_grad():
            v=w.detach().clone().requires_grad_()
            loss=objective(v);calls+=1
            g,=torch.autograd.grad(loss,v)
        tangent=g-w*(g*w).sum(dim=0,keepdim=True)/radius.square()
        if not bool(torch.isfinite(tangent).all()):raise RuntimeError('nonfinite sphere gradient')
        if float(tangent.norm())<1e-8:
            reason='tangent_stationary'
            break
        for backtrack in range(20):
            step=.5**backtrack
            trial=w-step*tangent
            n=trial.norm(dim=0,keepdim=True)
            if not bool((n>0).all()):continue
            trial=trial*radius/n
            value=float(objective(trial));calls+=1
            if math.isfinite(value) and value<current-1e-10:
                w=trial;current=value;accepted+=1;break
        else:
            reason='no_decreasing_projected_step'
            break
    out=anchor.clone();out[:,cols]=w.to(anchor)
    norm_error=float((out[:,cols].double().norm(dim=0)-radius.flatten()).abs().max())
    if norm_error>2e-6 or not math.isfinite(current) or current>loss_before:
        raise RuntimeError('sphere fit failed')
    for start in range(0,len(ids),block):
        stop=min(start+block,len(ids));mask=absent[start:stop]
        if bool(mask.any()) and not torch.equal(out[:,start:stop][:,mask],anchor[:,start:stop][:,mask]):
            raise RuntimeError('sphere fit changed unsupported competitor')
    return out,active,{'objective':'full_vocab_cross_entropy_source_sphere_frozen_unsupported','ridge':ridge,
        'train_eos_weight':eos_weight,'train_eos_id':eos_id,'joint_margin':joint_margin,'joint_margin_coefficient':1. if joint_margin is not None else 0.,'max_iter':max_iter,'objective_calls':calls,'accepted_steps':accepted,'stop_reason':reason,
        'loss_before':loss_before,'loss_after':current,'unsupported_columns_preserved':int(absent.sum()),
        'all_columns_present':len(ids),'max_active_norm_after':float(out[:,cols].norm(dim=0).max()),
        'max_norm_error':norm_error,'max_active_delta_norm':float((out[:,cols].double()-initial).norm(dim=0).max())}



@torch.no_grad()
def raw_train_joint_margins(w,x,labels,ids,eos_id,*,margin=.1):
    if eos_id not in ids or len(labels)!=len(x) or len(ids)<2:
        raise ValueError('invalid raw train margin inventory')
    eos_col=ids.index(eos_id)
    rows=[]
    for i,(feature,target) in enumerate(zip(x,labels)):
        z=feature.to(w)@w
        if not bool(torch.isfinite(z).all()):raise ValueError('nonfinite native score')
        if target==eos_id:
            strongest=torch.cat((z[:eos_col],z[eos_col+1:]))
            competitor_col=int(strongest.argmax())
            if competitor_col>=eos_col:competitor_col+=1
            lhs=eos_col;rhs=competitor_col;kind='STOP'
        else:
            lhs=ids.index(target);rhs=eos_col;kind='CONTINUE'
        actual=float(z[lhs].double()-z[rhs].double())
        rows.append(dict(index=i,target=target,kind=kind,competitor=ids[rhs],margin=actual,
                         violation=max(0.,margin-actual),satisfied=actual>=margin))
    return {'required_margin':margin,'all_satisfied':all(r['satisfied'] for r in rows),
            'groups':{kind:{'positions':sum(r['kind']==kind for r in rows),
                'satisfied':sum(r['kind']==kind and r['satisfied'] for r in rows),
                'minimum_margin':min((r['margin'] for r in rows if r['kind']==kind),default=None)}
                for kind in ('STOP','CONTINUE')},'rows':rows}

def summarize(rows):
    by={}
    for fam in ('A','B','R'):
        for split in ('train','heldout'):
            group=[r for r in rows if r['family']==fam and r['split']==split]
            ranks=[r['full_rank'][0]['rank'] for r in group if r['full_rank'] and r['full_rank'][0]['rank'] is not None]
            by[f'{fam}_{split}']={'attempts':len(group),'first_correct':sum(r['first_correct'] for r in group),
                'exact_eos':sum(r['exact_eos'] for r in group),'eventless':sum(bool(r['eventless_decisions']) for r in group),
                'learned_eos':sum(r['learned_eos'] for r in group),
                'first_rank_mean':sum(ranks)/len(ranks) if ranks else None}
    for split in ('train','heldout'):
        groups={}
        for r in rows:
            if r['family']=='R' and r['split']==split:groups.setdefault(r['pair'],{})[(r['assignment'],r['role'])]=r
        if not groups:continue
        pairs=[g for g in groups.values() if len(g)==4]
        if len(pairs)!=len(groups):raise RuntimeError('incomplete role contrasts')
        by[f'role_{split}']={'quadruples':len(pairs),'all_four_exact':sum(all(r['exact_eos'] for r in g.values()) for g in pairs),
            'same_scene_pairs':2*len(pairs),'same_scene_both_exact':sum(g[a,0]['exact_eos'] and g[a,1]['exact_eos'] for g in pairs for a in (0,1)),
            'assignment_pairs':2*len(pairs),'assignment_both_exact':sum(g[0,r]['exact_eos'] and g[1,r]['exact_eos'] for g in pairs for r in (0,1))}
    return by


def retention(before,after):
    a={r['case_id']:r for r in before};b={r['case_id']:r for r in after}
    if not a.keys()<=b.keys():raise ValueError('missing retention cases')
    return {f'{f}_{s}':{
        'acquired':sum(r['exact_eos'] for r in a.values() if r['family']==f and r['split']==s),
        'retained':sum(r['exact_eos'] and b[k]['exact_eos'] for k,r in a.items() if r['family']==f and r['split']==s)}
        for f in ('A','B','R') for s in ('train','heldout')}


def run(args,emit):
    begin=time.monotonic();ticks=0
    joint_ab=getattr(args,'sphere_ab_joint_margin',False)
    source=source_identity()
    torch.set_num_threads(1);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    assets={name:hashlib.sha256((args.assets/'data/gpt2'/name).read_bytes()).hexdigest() for name in LOCAL_ASSET_SHA}
    if assets!=LOCAL_ASSET_SHA:raise ValueError('public tokenizer asset pin mismatch')
    core=ZiwagoPureSynapticDialogueOrganismV14(root=args.assets,workers=1,cpu_threads=1,
          seed=args.seed,cortical_shape=(args.zones,args.width),speech_representation='coincidence',
          collect_telemetry=False)
    anchor=None
    try:
        cases,color_ids=panel(core,size=args.panel)
        ids=tuple(range(VOCAB_SIZE)) if args.vocabulary=='full' else (*color_ids.values(),core.eos_token_id)
        if args.vocabulary=='full' and set(core._id_to_token_raw)!=set(ids):
            raise ValueError('actual tokenizer inventory not canonical 50257')
        loop=core.spiking_language_loop
        loop.ensure_tokens(ids)
        check_vocab(core,ids)
        if getattr(loop,'decoder_axis',None) is not None:raise ValueError('unexpected decoder coordinate transform')
        core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False
        core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
        nonW=digest(core,omit_W=True);init=digest(core)
        anchor=loop.w_projector.detach().clone()
        emit({'stage':'start',**source,'baseline_ledger':BASELINE_LEDGER,
            'assets_sha256':assets,
            'device':'cpu','threads':torch.get_num_threads(),'seed':args.seed,'shape':[args.zones,args.width],
            'actual_vocabulary_count':len(ids),'vocab_order_sha256':data_sha256(list(ids)),
            'full_gpt2_competition':len(ids)==VOCAB_SIZE,
            'color_ids':color_ids,'eos':core.eos_token_id,'initial_sha':init,'initial_nonW_sha':nonW,
            'initial_W_sha':data_sha256(anchor),'recovery_cap':args.recovery,'release_adaptation':not args.no_release,
            'max_physical_ticks':args.max_ticks,'max_seconds':args.max_seconds,
            'panel':args.panel,'fit_protocol':'source_sphere_only' if args.sphere_only else 'historical_controls',
            'ab_train_eos_weight':args.sphere_ab_eos_weight,'joint_ab_margin':.1 if joint_ab else None,'cases':[asdict(c) for c in cases],
            'claim':'disposable actual native lexical/role diagnostic; no G3 or biological retention'})
        def guard(extra=0):
            nonlocal ticks
            ticks+=extra
            if ticks>args.max_ticks or time.monotonic()-begin>args.max_seconds:
                raise TimeoutError('experiment budget reached')
        def install(w):
            if w.shape!=anchor.shape or not bool(torch.isfinite(w).all()):raise ValueError('invalid native W')
            with torch.no_grad():core.spiking_language_loop.w_projector.copy_(w)
            check_vocab(core,ids)
            if digest(core,omit_W=True)!=nonW:raise RuntimeError('non-W state changed at fit boundary')
        def capture_group(fam):
            before=digest(core);rows=[]
            with ExternalEvaluationBackupCache() as cache:
                for c in cases:
                    if c.family!=fam or c.split!='train':continue
                    guard()
                    row=capture(core,c,ids,cache,recovery=args.recovery,release=not args.no_release)
                    guard(row[2]['physical_ticks']);rows.append(row)
            after=digest(core)
            if before!=after or digest(core,omit_W=True)!=nonW:raise RuntimeError('native capture source changed')
            emit({'stage':'capture_'+fam,'rows':[q[2] for q in rows],'captured_events':sum(len(q[1]) for q in rows),
                'expected_positions':2*len(rows),'support':{str(i):sum(q[1].count(i) for q in rows) for i in [*color_ids.values(),core.eos_token_id]},
                'exact_restore':True,'nonW_sha':nonW,'capture_owner_W_sha':data_sha256(loop.w_projector),
                'ticks_total':ticks})
            return rows
        def evaluate(stage,fams):
            before=digest(core);rows=[]
            with ExternalEvaluationBackupCache() as cache:
                for c in cases:
                    if c.family not in fams:continue
                    guard()
                    row=free(core,c,ids,cache,recovery=args.recovery,release=not args.no_release,max_tokens=args.max_tokens)
                    guard(row['physical_ticks']);rows.append(row)
                hit,miss=cache.hits,cache.misses
            after=digest(core)
            if before!=after or digest(core,omit_W=True)!=nonW:raise RuntimeError('native evaluation source changed')
            emit({'stage':stage,'rows':rows,'aggregate':summarize(rows),'same_owner_restore':True,
                  'state_sha':after,'nonW_sha':nonW,'cache':[hit,miss],'ticks_total':ticks})
            return rows
        modes={'centered_ridge':centered_ridge,'frozen_competitor_ce':frozen_competitor_fit}
        if args.sphere_only:modes={'sphere_ce':sphere_competitor_fit}
        capture_method='sphere_ce' if args.sphere_only else 'centered_ridge'
        def propose(method,rows,*,eos_weight=1.,margin=None,measure_joint=False):
            x,y=training_arrays(rows)
            guard()
            kwargs={'ridge':args.ridge}
            if method in ('frozen_competitor_ce','sphere_ce'):kwargs['max_iter']=args.fit_steps
            if eos_weight!=1.:
                if method!='sphere_ce':raise ValueError('EOS weighting requires sphere protocol')
                kwargs.update(eos_id=core.eos_token_id,eos_weight=eos_weight)
            if margin is not None:
                if method!='sphere_ce':raise ValueError('joint margin requires sphere protocol')
                kwargs.update(eos_id=core.eos_token_id,joint_margin=margin)
            w,support,detail=modes[method](anchor,x,y,ids,**kwargs)
            detail.update(supported_token_ids=list(support),train_events=len(y),W_sha=data_sha256(w),
                          original_anchor_W_sha=data_sha256(anchor),
                          unsupported_count=len(ids)-len(support),capture_keys=[q[2]['key'] for q in rows])
            if measure_joint:
                detail['raw_train_joint_margins']=raw_train_joint_margins(w,x,y,ids,core.eos_token_id)
            guard()
            emit({'stage':'fit_'+method,**detail})
            return w
        initial_A=evaluate('initial_A',('A',));a=capture_group('A')
        fits_A={};results_A={}
        for method in modes:
            fits_A[method]=propose(method,a);install(fits_A[method])
            results_A[method]=evaluate('A_'+method,('A',))
        comparison={'A':{method:summarize(rows) for method,rows in results_A.items()}}
        if args.sphere_controls:
            x,y=training_arrays(a)
            active=tuple(sorted(set(y),key=ids.index))
            projected,info=project_supported_to_source_norm(anchor,fits_A['frozen_competitor_ce'],active,ids)
            emit({'stage':'fit_A_postfit_source_norm',**info,'W_sha':data_sha256(projected),'supported_token_ids':list(active)})
            install(projected);del projected
            post_norm=evaluate('A_postfit_source_norm',('A',))
            fitted,active,info=sphere_competitor_fit(anchor,x,y,ids,ridge=args.ridge,max_iter=args.fit_steps)
            emit({'stage':'fit_A_sphere_ce',**info,'W_sha':data_sha256(fitted),'supported_token_ids':list(active)})
            install(fitted);del fitted
            sphere=evaluate('A_sphere_ce',('A',))
            comparison['A_sphere_controls']={'postfit_source_norm':summarize(post_norm),
                                              'sphere_ce':summarize(sphere)}
        if args.through!='A':
            install(fits_A[capture_method])
            # This one actual teacher capture is shared by both methods. No
            # second hidden history trained on the competing heldout outcomes.
            b=capture_group('B')
            del fits_A
            results_AB={};fits_AB={}
            comparison['B_only']={};comparison['cumulative_AB']={}
            if joint_ab:
                del comparison['B_only']
                for label,margin in (('baseline',None),('joint_margin',.1)):
                    w=propose('sphere_ce',a+b,margin=margin,measure_joint=True)
                    install(w);del w
                    cum=evaluate('AB_'+label,('A','B'))
                    comparison['cumulative_AB'][label]={'performance':summarize(cum),
                        'retention_A':retention(results_A['sphere_ce'],cum)}
            for method in (() if joint_ab else modes):
                wb=propose(method,b);install(wb)
                bo=evaluate('B_only_'+method,('A','B'));del wb
                w=propose(method,a+b,eos_weight=args.sphere_ab_eos_weight);install(w)
                cum=evaluate('AB_'+method+('_weighted_eos' if args.sphere_ab_eos_weight!=1. else ''),('A','B'))
                comparison['B_only'][method]={'performance':summarize(bo),'retention_A':retention(results_A[method],bo)}
                comparison['cumulative_AB'][method]={'performance':summarize(cum),'retention_A':retention(results_A[method],cum)}
                fits_AB[method]=w;results_AB[method]=cum
            if args.through=='R':
                install(fits_AB[capture_method])
                r=capture_group('R');del fits_AB
                comparison['cumulative_ABR']={}
                for method in modes:
                    candidate=propose(method,a+b+r);install(candidate);del candidate
                    rr=evaluate('ABR_'+method,('A','B','R'))
                    comparison['cumulative_ABR'][method]={'performance':summarize(rr),'retention_AB':retention(results_AB[method],rr)}
        install(anchor)
        restored=digest(core)
        if init!=restored:raise RuntimeError('initial native owner not restored')
        terminal_source=source_identity()
        verify_source_identity(source,terminal_source)
        result={'stage':'summary',**terminal_source,'source_identity_unchanged':True,
            'source_restored':True,'all_nonW_unchanged':True,
            'initial_state_sha':init,'restored_state_sha':restored,
            'actual_vocabulary_count':len(ids),'full_gpt2_competition':len(ids)==VOCAB_SIZE,
            'total_physical_ticks_including_discarded_scout':ticks,'seconds':time.monotonic()-begin,
            'initial_A':summarize(initial_A),'fit_protocol':'source_sphere_only' if args.sphere_only else 'historical_controls',
            'comparison':comparison,'ab_train_eos_weight':args.sphere_ab_eos_weight,'joint_ab_margin':.1 if joint_ab else None,'release_permitted':False,
            'claim':'W-only acquisition/retention with stock native full registered vocabulary; bounded synthetic lexical and role prompts, not G3 language or biological retention'}
        emit(result)
        return result
    finally:
        if anchor is not None:
            with torch.no_grad():
                if core.spiking_language_loop.w_projector.shape==anchor.shape:
                    core.spiking_language_loop.w_projector.copy_(anchor)
        core.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--zones',type=int,default=2)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--seed',type=int,default=71)
    p.add_argument('--vocabulary',choices=['pilot','full'],default='full')
    p.add_argument('--panel',choices=['tiny','historical'],default='tiny')
    p.add_argument('--through',choices=['A','AB','R'],default='R')
    p.add_argument('--recovery',type=int,choices=[0,1],default=1)
    p.add_argument('--no-release',action='store_true')
    p.add_argument('--sphere-only',action='store_true',help='source-sphere CE on original anchor for A-only, B-only and cumulative AB; capture B under A candidate')
    p.add_argument('--sphere-ab-eos-weight',type=float,choices=[1.,2.],default=1.,help='fixed train-only EOS weight for AB sphere fit; A and B-only unchanged')
    p.add_argument('--sphere-ab-joint-margin',action='store_true',help='paired AB native raw STOP/CONTINUE margin .1 coefficient 1; skip B-only rollout')
    p.add_argument('--sphere-controls',action='store_true',help='A-only postfit projection and source-sphere CE')
    p.add_argument('--max-tokens',type=int,choices=[2,3],default=3)
    p.add_argument('--fit-steps',type=int,default=40)
    p.add_argument('--ridge',type=float,default=.1)
    p.add_argument('--max-ticks',type=int,default=3000)
    p.add_argument('--max-seconds',type=float,default=600.)
    args=p.parse_args(argv)
    if (not 2<=args.zones<=16 or args.width not in (128,256,512,1024)
            or not 1<=args.fit_steps<=100 or not math.isfinite(args.ridge) or args.ridge<=0
            or not 1<=args.max_ticks<=10000 or not math.isfinite(args.max_seconds) or args.max_seconds<=0
            or (args.sphere_controls and (args.through!='A' or args.sphere_only))
            or (args.sphere_ab_eos_weight!=1. and (not args.sphere_only or args.through!='AB'))
            or (args.sphere_ab_joint_margin and (not args.sphere_only or args.through!='AB' or args.sphere_ab_eos_weight!=1.))):
        p.error('invalid bounded diagnostic settings')
    with args.output.open('x') as out:
        def emit(o):
            print(json.dumps(o,ensure_ascii=False,allow_nan=False),file=out,flush=True)
        try:
            result=run(args,emit)
        except Exception as exc:
            emit({'stage':'terminal_error','type':type(exc).__name__,'error':str(exc),'release_permitted':False})
            raise
    print(json.dumps({'status':'complete','vocabulary':result['actual_vocabulary_count'],
                      'ticks':result['total_physical_ticks_including_discarded_scout'],'seconds':result['seconds']}))
    return 0


if __name__=='__main__':raise SystemExit(main())
