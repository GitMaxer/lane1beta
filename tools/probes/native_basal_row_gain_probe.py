#!/usr/bin/env python3
"""Disposable CPU Flat: observed native dendritic basal writer and detached gains.

No intervention in training, no inference hook, no heldout anchors, no master.
A/B are real public BPE supervised training waves. Candidate gains reach only
private weight/shield copies using the actual local basal update function.
"""
from __future__ import annotations
import argparse
import copy
from contextlib import contextmanager, ExitStack
from dataclasses import fields, is_dataclass
from functools import wraps
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.probes.native_full_vocab_retention import LOCAL_ASSET_SHA, source_identity, verify_source_identity, generation
from tools.probes.basal_row_gain_feasibility import coefficients, solve, global_gain
from ziwago.app.data import TokenizedDialogPair
from ziwago.cognition.language.parts.regulators import ReadoutRegulators
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256

PIN='30bda21e216b1053e730d6742d43dbf687bda868'
RUNTIME_SHA='6dac19019ffd18de570809a18b61409f04dbf9e8f2e64d51bbcab8c42f206f99'
A=[('A0','The cloth is green. Name its color.','green'),
   ('A1','The cloth is yellow. Name its color.','yellow'),
   ('A2','A green lantern glows. Which color is it?','green'),
   ('A3','A yellow lantern glows. Which color is it?','yellow')]
B=[('B0','The bead is orange. Name its color.','orange'),
   ('B1','A purple banner hangs. Which color is it?','purple')]
FRACTIONS=(0.,.01,.05,.10,.25,.50,1.)


def diff_paths(a,b,path=()):
    if sha(a)==sha(b):return []
    if isinstance(a,dict) and isinstance(b,dict):
        return [v for k in set(a)|set(b) for v in diff_paths(a.get(k),b.get(k),path+(str(k),))]
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)) and len(a)==len(b):
        return [v for i,(x,y) in enumerate(zip(a,b)) for v in diff_paths(x,y,path+(str(i),))]
    return [dict(path='.'.join(path),a_sha=sha(a),b_sha=sha(b),a_repr=str(a)[:200],b_repr=str(b)[:200])]


def stamp_version_diffs(a,b):
    differences=diff_paths(a,b)
    pattern=r'core\._apical_episode_cache\.memory_stamp\.items\.\d+\.items\.5'
    for entry in differences:
        if not re.fullmatch(pattern,entry['path']) or not entry['a_repr'].isdigit() or not entry['b_repr'].isdigit():
            raise RuntimeError('stock discrepancy outside exact source-local stamp version counters: '+entry['path'])
        entry['version_delta']=int(entry['b_repr'])-int(entry['a_repr'])
        if entry['version_delta']<=0:raise RuntimeError('nonincreasing same-owner stamp version')
    return sorted(differences,key=lambda e:e['path'])


def digest(core):return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
def report_sha(report):return data_sha256({k:v for k,v in report.items() if k not in ('elapsed_sec','throughput_tok_per_sec')})
def sha(t):return data_sha256(t)


@contextmanager
def bind(obj,name,decorator):
    had=name in vars(obj);prior=vars(obj).get(name);original=getattr(obj,name)
    setattr(obj,name,decorator(original))
    try:yield
    finally:
        if had:setattr(obj,name,prior)
        else:delattr(obj,name)


def plain(value):
    if is_dataclass(value):return {f.name:plain(getattr(value,f.name)) for f in fields(value)}
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return type(value)(plain(v) for v in value)
    return value


@contextmanager
def observe_ticks(core):
    ticks=[]
    def tick_wrap(orig):
        @wraps(orig)
        def wrapped(*args,**kwargs):
            start=int(core.chemistry.tick)
            out=orig(*args,**kwargs)
            frames=tuple(getattr(out,'zone_event_frames',()))
            end=int(core.chemistry.tick)
            if end!=start+1 or len(frames)!=1 or frames[0].tick_id!=end:
                raise RuntimeError('actual native integrated tick coverage mismatch')
            ticks.append(dict(tick=end,active_zone_ids=list(frames[0].active_zone_ids),frame_sha=sha(plain(frames[0]))))
            return out
        return wrapped
    with bind(core._require_life(),'tick',tick_wrap):yield ticks


@contextmanager
def observe(core, capture_w):
    ro=core.dendritic_plateau_readout
    captured=[];current=[]
    def target_wrap(orig):
        @wraps(orig)
        def wrapped(d_nmda,q_norm,target_col,f_mod,auxiliary_logits=None):
            current.append(dict(target=int(ro.col_to_tok[target_col]),target_col=int(target_col),
                                f_mod=float(f_mod),q_norm=q_norm.clone(),
                                auxiliary_logits=None if auxiliary_logits is None else auxiliary_logits.clone()))
            try:
                before=len(captured)
                report=orig(d_nmda,q_norm,target_col,f_mod,auxiliary_logits)
                if len(captured)-before!=report['readout_token_updates']:
                    raise RuntimeError('basal capture versus actual update count mismatch')
                return report
            finally:current.pop()
        return wrapped
    def update_wrap(orig):
        @wraps(orig)
        def wrapped(readout,w,d_nmda,error,scale,protect=False,row_gain=None):
            if w is not ro.w_dend_out:return orig(readout,w,d_nmda,error,scale,protect,row_gain)
            if len(current)!=1 or readout is not ro or protect:
                raise RuntimeError('not the expected immediate basal writer seam')
            rows=torch.nonzero(d_nmda,as_tuple=False).flatten()
            if rows.numel()==0:raise RuntimeError('no actual NMDA rows')
            shield=ro._regulators.shield
            slow=shield.u_slow.index_select(0,rows).clone()
            att=shield._attenuation(slow).clone()
            rec=dict(current[-1],d=d_nmda.clone(),error=error.clone(),rows=rows.clone(),
                     scale=float(scale),gain=None if row_gain is None else row_gain.clone(),
                     prior_slow=slow,attenuation=att,active_ids=tuple(ro.col_to_tok))
            if capture_w:
                rec.update(before=w.clone(),shield=copy.deepcopy(shield))
            result=orig(readout,w,d_nmda,error,scale,protect,row_gain)
            if capture_w:
                rec.update(after=w.clone(),after_shield=sha(shield.export_state_dict()))
            captured.append(rec)
            return result
        return wrapped
    with ExitStack() as stack:
        stack.enter_context(bind(ro,'_learn_readout_token',target_wrap))
        stack.enter_context(bind(ro._regulators,'apply_local_update',update_wrap))
        ticks=stack.enter_context(observe_ticks(core))
        yield captured,ticks


def stage_records(captured,cases,core):
    if len(captured)!=2*len(cases):raise RuntimeError('missing actual content/EOS writer')
    for i,case in enumerate(cases):
        target=core.encode_text(case[2])
        if len(target)!=1 or [x['target'] for x in captured[i*2:i*2+2]]!=[target[0],core.eos_token_id]:
            raise RuntimeError('actual writer target order mismatch')
        for p,row in enumerate(captured[i*2:i*2+2]):row.update(case=case[0],position=p)
    return captured


def dense_gain(rec):
    return rec['gain'] if rec['gain'] is not None else torch.ones_like(rec['prior_slow'])


def replay(rec,multiplier):
    """Use actual native local writer against independent weight/shield storage."""
    reg=ReadoutRegulators(rec['d'].numel())
    reg.shield=copy.deepcopy(rec['shield'])
    w=rec['before'].clone()
    gain=rec['gain']
    if multiplier is not None:gain=dense_gain(rec)*multiplier.to(dense_gain(rec))
    reg.apply_local_update(SimpleNamespace(learning_enabled=True),w,rec['d'],rec['error'],rec['scale'],row_gain=gain)
    return w,sha(reg.shield.export_state_dict())


def arr(t):return t.detach().cpu().tolist()


def compact(rec):
    rows=rec['rows']
    return dict(case=rec['case'],position=rec['position'],target=rec['target'],
                active_ids=list(rec['active_ids']),f_mod=rec['f_mod'],scale=rec['scale'],
                rows=arr(rows),d=arr(rec['d'][rows]),error=arr(rec['error']),
                native_gain=arr(dense_gain(rec)),prior_slow=arr(rec['prior_slow']),attenuation=arr(rec['attenuation']),
                q_sha=sha(rec['q_norm']),aux_sha=sha(rec['auxiliary_logits']))


def score(ro,w,record,ids):
    # ReadoutMath.sparse_logits mutates last_sparse_rows, so a detached shallow
    # object owns that telemetry; it never scores with core/SWR/bank/CA3.
    v=ReadoutMath.sparse_logits(copy.copy(ro),record['d'],w,len(ids))*ro.logit_scale
    target_col=ids.index(record['target'])
    competitors=torch.cat((v[:target_col],v[target_col+1:]))
    return dict(logits=arr(v),rank=1+int((v>v[target_col]).sum()),worst_rank=int((v>=v[target_col]).sum()),
                margin=float(v[target_col]-competitors.max()),winner=int(ids[int(v.argmax())]))


def analyze(ro,rec,anchors):
    rows=rec['rows'];ids=rec['active_ids'];d=rec['d'];err=rec['error'].double();scale=rec['scale']
    if scale<=0 or float(err.square().sum())<=0:raise RuntimeError('no genuine positive-scale error writer')
    replay_stock,trace_sha=replay(rec,None)
    all_one,all_one_trace=replay(rec,torch.ones_like(rows,dtype=torch.float64))
    if sha(replay_stock)!=sha(rec['after']) or sha(all_one)!=sha(rec['after']) or trace_sha!=rec['after_shield'] or all_one_trace!=trace_sha:
        raise RuntimeError('detached actual native stock replay not bit exact')
    a=dense_gain(rec);h=rec['attenuation']
    old=torch.stack([r['d'][rows] for r in anchors if r['position']==0])
    alpha=torch.full((old.shape[0],),1./old.shape[0],dtype=torch.float64)
    b,c=coefficients(d[rows],old,a,h,alpha)
    total_b,total_c=float(b.sum()),float(c.sum())
    if total_b<=0:raise RuntimeError('zero stock objective')
    before=rec['before'];n=len(ids)
    # Both analytic errors and actual rounded native delta tracked. No
    # denominator involving post-Fisher or other write sources.
    fixed=anchors+[rec]
    pre=[score(ro,before,r,ids) for r in fixed]
    old_all=torch.stack([r['d'].double() for r in fixed])
    arms=[]
    def analyze_arm(mode,fraction,g):
        w,trace=replay(rec,g)
        delta=(w.double()-before.double())
        if bool(delta[:,n:].any()):raise RuntimeError('inactive column changed')
        absent=torch.ones(d.numel(),dtype=torch.bool);absent[rows]=False
        if bool(delta[absent,:].any()):raise RuntimeError('inactive row changed')
        actual=delta[:, :n]
        pred=(d[rows].double()*a.double()*h.double()*g).unsqueeze(1)*err.unsqueeze(0)*scale
        actual_rows=actual[rows]
        realized=old_all@actual
        # scalar projected along actual error direction, divided by scale.
        proj=(realized@err)/(err.square().sum()*scale)
        analytic=(old_all[:,rows]@(d[rows].double()*a.double()*h.double()*g))
        read=[]
        for i,r in enumerate(fixed):
            post=score(ro,w,r,ids)
            drift=[v-u for u,v in zip(pre[i]['logits'],post['logits'])]
            read.append(dict(case=r['case'],position=r['position'],target=r['target'],before=pre[i],after=post,
                             native_float_logit_drift=drift,max_abs_logit_drift=max(map(abs,drift)),
                             projected_actual=float(proj[i]),projected_analytic=float(analytic[i])))
        cost_actual=float(alpha@proj[:len(anchors):2])
        return dict(mode=mode,budget_fraction=fraction,budget=total_c*fraction,
                   analytic_benefit=float(b@g),analytic_cost=float(c@g),
                   realized_benefit=float(proj[-1]),realized_aggregate_cost=cost_actual,
                   analytic_benefit_fraction=float(b@g)/total_b,
                   max_weight_rounding_residual=float((actual_rows-pred).abs().max()),
                   max_projected_residual=float((proj-analytic).abs().max()),
                   positive_rows=int((g>0).sum()),fractional_rows=int(((g>0)&(g<1)).sum()),
                   updated_weight_values=int((actual!=0).sum()),post_w_sha=sha(w),shield_sha=trace,
                   reads=read,g=arr(g))
    for f in FRACTIONS:
        for mode,fn in [('optimal',solve),('global',global_gain)]:
            g=fn(b,c,total_c*f)
            arms.append(analyze_arm(mode,f,g))
    return dict(case=rec['case'],target=rec['target'],active_ids=list(ids),active_rows=len(rows),
                stock_benefit=total_b,stock_cost=total_c,stock_replay_exact=True,
                stock_before_w_sha=sha(before),stock_after_w_sha=sha(rec['after']),
                stock_before_active_rows=arr(before[rows,:n]),stock_after_active_rows=arr(rec['after'][rows,:n]),
                stock_before_shield_sha=sha(rec['shield'].export_state_dict()),stock_after_shield_sha=trace_sha,
                zero_cost_positive_benefit_rows=int(((b>0)&(c==0)).sum()),
                positive_cost_benefit_rows=int(((b>0)&(c>0)).sum()),
                support_all_overlapping=not bool(((b>0)&(c==0)).any()),
                alpha=arr(alpha),b=arr(b),c=arr(c),arms=arms,writer=compact(rec))


def run(args):
    torch.set_num_threads(1);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    started=time.monotonic();source=source_identity()
    head=source['source_checkout_sha']
    if head!=PIN:
        parent=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD^'],capture_output=True,text=True,check=True).stdout.strip()
        if parent!=PIN:raise RuntimeError('not the pinned source or direct detached research commit')
    if source['runtime_source_sha256']!=RUNTIME_SHA or source['source_checkout_tracked_dirty'] is not False:
        raise RuntimeError('must use exact clean pinned runtime bytes')
    assets={name:hashlib.sha256((args.assets/'data/gpt2'/name).read_bytes()).hexdigest() for name in LOCAL_ASSET_SHA}
    if assets!=LOCAL_ASSET_SHA:raise RuntimeError('public BPE asset pin mismatch')
    core=ZiwagoPureSynapticDialogueOrganismV14(root=args.assets,workers=1,cpu_threads=1,seed=args.seed,
                 cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
    def emit(obj):
        with args.output.open('a',encoding='utf-8') as f:f.write(json.dumps(obj,allow_nan=False)+'\n')
    try:
        ro=core.dendritic_plateau_readout
        if len(core._id_to_token_raw)!=50257:raise RuntimeError('not public GPT2 BPE vocabulary')
        def train(cases,wave):
            pairs=[TokenizedDialogPair('native_basal_gain_fixture',core.encode_text(c[1]),core.encode_text(c[2]),quality_reward_hint=1.) for c in cases]
            return core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=['dendritic'])
        def restore(state,expected):
            core.load_runtime_state(state,remove_missing_attributes=True)
            if digest(core)!=expected or sha(state)!=expected:raise RuntimeError('exact runtime and RNG restore failed')
        initial=core.export_runtime_state();initial_sha=sha(initial)
        if digest(core)!=initial_sha:raise RuntimeError('initial runtime snapshot mismatch')
        emit(dict(stage='start',source=source,assets=assets,seed=args.seed,shape=[4,256],d_dend=ro.d_dend,
                  tokenizer_vocabulary=50257,dendritic_vocabulary='native dynamic active columns only',
                  initial_sha=initial_sha,probe_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  solver_sha=hashlib.sha256(Path(__file__).with_name('basal_row_gain_feasibility.py').read_bytes()).hexdigest(),
                  torch=str(torch.__version__),cases_A=A,cases_B=B,release_permitted=False))
        t0=int(core.chemistry.tick)
        with observe(core,False) as (anchors,ticks):
            ra=train(A,1)
        stage_records(anchors,A,core)
        if ra['readout_token_updates']!=len(anchors) or [r['tick'] for r in ticks]!=list(range(t0+1,int(core.chemistry.tick)+1)):
            raise RuntimeError('A actual training accounting mismatch')
        after_A=core.export_runtime_state();after_A_sha=sha(after_A)
        if digest(core)!=after_A_sha:raise RuntimeError('A state snapshot mismatch')
        a_ids=tuple(ro.col_to_tok)
        a_scores=[score(ro,ro.w_dend_out,r,a_ids) for r in anchors]
        emit(dict(stage='A',report=ra,actual_ticks=ticks,owner_after_sha=after_A_sha,
                  captured_train_anchors=[compact(r) for r in anchors],basal_fixed_train_scores=a_scores,
                  basal_content_rank1=sum(s['worst_rank']==1 for s,r in zip(a_scores,anchors) if r['position']==0),
                  actual_dendritic_vocab=list(a_ids),not_free_acquisition=True))
        for case in B:
            if time.monotonic()-started>args.max_seconds:raise TimeoutError('probe budget reached')
            restore(after_A,after_A_sha)
            # Unobserved stock run first: receipt and whole runtime must match
            # instrumented stock from identical owner, including RNG digest.
            with observe_ticks(core) as stock_ticks:rb0=train([case],2)
            stock_sha=digest(core);stock_state=core.export_runtime_state()
            restore(after_A,after_A_sha)
            # Entirely unobserved repeat controls exact cumulative native
            # tensor version counters after snapshot restore.
            with observe_ticks(core) as repeat_ticks:rb1=train([case],2)
            repeat_sha=digest(core);repeat_state=core.export_runtime_state()
            stock_repeat_diff=stamp_version_diffs(stock_state,repeat_state)
            if report_sha(rb1)!=report_sha(rb0):raise RuntimeError('stock repeat semantic receipt mismatch')
            restore(after_A,after_A_sha)
            t0=int(core.chemistry.tick)
            with observe(core,True) as (captured,ticks):
                rb=train([case],2)
            stage_records(captured,[case],core)
            observed_sha=digest(core);now=core.export_runtime_state()
            observed_diff=stamp_version_diffs(repeat_state,now)
            if stock_ticks!=repeat_ticks or repeat_ticks!=ticks or report_sha(rb)!=report_sha(rb0) or [(e['path'],e['version_delta']) for e in observed_diff]!=[(e['path'],e['version_delta']) for e in stock_repeat_diff]:
                emit(dict(stage='observer_mismatch',stock_sha=stock_sha,repeat_sha=repeat_sha,observed_sha=observed_sha,
                          stock_repeat_diff=stock_repeat_diff,observed_diff=observed_diff))
                raise RuntimeError('observed differences do not match unobserved source-local version deltas')
            if rb['readout_token_updates']!=len(captured) or [r['tick'] for r in ticks]!=list(range(t0+1,int(core.chemistry.tick)+1)):
                raise RuntimeError('B actual training accounting mismatch')
            # B content only, EOS writer counted and separately observed.
            outcome=analyze(ro,captured[0],anchors)
            if digest(core)!=observed_sha:raise RuntimeError('detached candidate modified trained native owner')
            restore(after_A,after_A_sha)
            emit(dict(stage='B',case=case[0],report=rb,stock_owner_after_sha=stock_sha,stock_repeat_owner_sha=repeat_sha,observed_owner_sha=observed_sha,
                      stock_observer_raw_exact=stock_sha==observed_sha,stock_observer_except_exact_stamp_versions=True,
                      stock_repeat_delta=stock_repeat_diff,observed_repeat_delta=observed_diff,
                      exact_A_restore=True,actual_ticks=ticks,stock_ticks=stock_ticks,repeat_ticks=repeat_ticks,physical_frame_parity=True,eos_writer=compact(captured[1]),analysis=outcome))
        free=[]
        # Stock A only; this read does not apply or evaluate a candidate. The
        # user's actual native free path is distinct from frozen basal ranks.
        for case in A:
            try:
                with core.evaluation_context(strict_content=True):
                    result=generation(core,case[1],recovery=1,release=True,max_tokens=2)
                free.append(dict(case=case[0],expected=case[2],result=result))
            except Exception as exc:
                free.append(dict(case=case[0],expected=case[2],error=type(exc).__name__+': '+str(exc)))
            if digest(core)!=after_A_sha:raise RuntimeError('stock A free eval changed owner')
        emit(dict(stage='stock_A_free',results=free,exact_A_restore=True,not_candidate_evaluation=True))
        restore(initial,initial_sha)
        verify_source_identity(source,source_identity())
        emit(dict(stage='terminal',status='complete',initial_exact_restore=True,release_permitted=False,
                  seconds=time.monotonic()-started))
    finally:core.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=71)
    p.add_argument('--max-seconds',type=float,default=180.)
    args=p.parse_args()
    if args.output.exists():raise ValueError('refuse overwrite receipt')
    run(args)

if __name__=='__main__':main()
