"""Native ordered-context training and signed directional consistency.

Small synthetic fixture only; fit diagnostic axes from training observations,
never feed them to native generation, and never fit on fresh families.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import tempfile
import time
import numpy as np
import torch

from tools.probes.cam_native_phase6 import _build_forks
from tools.probes.cam_native_phase8 import _read_row, fresh_pairs
from tools.probes.cam_native_phase9 import inventory,curriculum,_wave,_same_exposure,_pair,MODULES,POLICIES
from tools.probes.cam_direction_coherence import coherence,difference
from ziwago.organism.trace_anchor import save_trace_anchor,preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import ExposurePlan,yoked_training_trial,plan_from_pilot,training_manifest
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_eval import admit_forks,score_fork_pairs
from ziwago.research.cam_context_transport import ContextTransport,context_transport_trial
from ziwago.research.cam_context_frontier import _native_distribution
from ziwago.research.cam_quiet import QuietPolicy,settle_quiet,protected_witness
from ziwago.evaluation.native_generation_probe import run_native_generation_probe

MODES=('native','consistent','angle_control')
STAGES=('raw','ca3','prep','query','mesh','mesh_input','decoder','logits')
ARM_MODES={'native':MODES,'consistent':('native','consistent'),'angle_control':('angle_control',)}

def fresh_inventory():
    specs=(('quux inhibit','basal','apical'),('not corge','dendrites','top-down'),
           ('corge not','predictions bottom-up','inhibit'),('inhibit quux','sensory signals','neurons'))
    return tuple(_pair(f'x-fresh-{i}',f'x-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                 for i,(marker,prefix,tail) in enumerate(specs))

def train_wave(core,make,indices,anchor,source,mode,*,plan=None,pilot=False):
    pairs=make();manifest=training_manifest(pairs,MODULES,2,mode)
    pos=tuple(i for p in pairs for i in range(len(p.response_ids)+1));start=int(core.chemistry.tick)
    if not pilot:
        if plan.positions!=pos:raise ValueError('Physical positions changed')
        plan=ExposurePlan(pos,plan.window_ticks,manifest)
    with yoked_training_trial(core,mode='observe' if pilot else 'active',positions=pos,training_sha256=manifest,
            anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,
            policy=ContextTransport(),query_mode=mode,train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchor,
            source_sha256=source,disposable=True) as queries, fork_training_trial(core,policy=ForkCreditPolicy(0. if pilot else .5,.15,.5,True),
            train_pairs=pairs,fork_indices=indices,training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as credit:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=2,training_modules=MODULES,query_preparation_mode=mode,
            **({'mesh_recovery_extra_windows':1} if pilot else {}))
    return dict(manifest=manifest,mode=mode,physical_ticks=int(core.chemistry.tick)-start,
                updates=result['spiking_token_updates'],query_receipts=queries,physical_receipts=physical,credit_receipts=credit),plan_from_pilot(physical,manifest) if pilot else None

def _np(x):return x.detach().cpu().double().numpy().copy()

def _capture_side(core,case,decl,mode,charge,remaining):
    # Actual native read-only preparation, same exact initial state each side,
    # then real physical conditional prefix advances; no motor commit.
    with core.evaluation_context(strict_content=True),context_transport_trial(core,ContextTransport()) as trace:
        before=int(core.chemistry.tick);core.moe_cortex.release_fast_spike_adaptation()
        raw=core.compute_stimulus_vec64(core.encode_text(case.prompt));bindings=core.role_filler_binder.extract_slot_bindings(case.prompt)
        q,poles,_=core._prepare_language_query(case.prompt,raw,use_ngrams=False,fast=True,role_filler_bindings=bindings,query_preparation_mode=mode)
        q=core._decoder_query(q,poles).detach().clone();charge(int(core.chemistry.tick)-before)
        if len(trace['queries'])!=1 or len(poles)!=1:raise RuntimeError('One actual prompt-pole required')
        obs=trace['queries'][0]
        if ('actual_prep_input' not in obs or not torch.equal(q.cpu(),obs['chosen_answer_query'])
            or not torch.equal(q.cpu(),obs['prepared_query'])):raise RuntimeError('Actual preparation/decoder query evidence mismatch')
        history=[]
        for i in range(decl['position']+1):
            remaining();r=_native_distribution(core,q,decl['prefix'][:i],i);charge(r['physical_ticks'])
            x,row=_read_row(core,r,trace);history.append(row)
        t=trace['rows'][-1];vectors=t['vectors']
        if not torch.equal(vectors['query'],q.cpu()):raise RuntimeError('Actual mesh query differs from prepared query')
        logits=_np(vectors['logits'])
        eventful=r['eventful']
        result=dict(raw=_np(obs['raw']),ca3=_np(obs['native_poles'][0]),prep=_np(obs['actual_prep_input']),
                    query=_np(q),mesh=_np(vectors['mesh_state']),mesh_input=_np(vectors['token_input']),decoder=x.astype(np.float64) if x is not None else None,
                    logits=logits if eventful else None)
        return result,dict(history=history,eventful=eventful,eos_margin=r['raw_eos']['eos_margin'] if eventful else None,
                           raw_logits_sha256=r['raw_logits_sha256'],prep_chosen_l2=float(np.linalg.norm(result['prep']-result['query'])),
                           raw_sha256=data_sha256(obs['raw']),native_pole_sha256=data_sha256(obs['native_poles'][0]),
                           prep_sha256=data_sha256(obs['actual_prep_input']),query_sha256=data_sha256(q),
                           mesh_sha256=data_sha256(vectors['mesh_state']),mesh_input_sha256=data_sha256(vectors['token_input']))

def evaluate(core,train,probe,fresh,modes,*,old=(),max_ticks=8192,max_seconds=300.):
    pinned=_identity(core);source=runtime_source_sha256();clock=int(core.chemistry.tick);started=time.monotonic();used=0
    def exact():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=clock or runtime_source_sha256()!=source:raise RuntimeError('Exact frontier anchor changed')
    def remaining():
        t=max_seconds-(time.monotonic()-started);p=max_ticks-used
        if t<=0 or p<=0:raise TimeoutError('No partial Phase X frontier')
        return dict(max_seconds=t,max_physical_ticks=p)
    def charge(n):
        nonlocal used
        used+=n;remaining()
    with tempfile.TemporaryDirectory(prefix='cam_phase10_') as d:
        path=Path(d)/'fixture.pt';receipt=save_trace_anchor(core,path)
        if preflight_trace_anchor(core,path,receipt).get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified frontier source')
    results={}
    try:
        pairs=tuple(train)+tuple(fresh)
        with core.evaluation_context(strict_content=True):decl=admit_forks(core,pairs)
        exact();by={d['pair_id']:d for d in decl};W=core.spiking_language_loop.w_projector.detach().cpu().double().numpy().copy();cols=core.spiking_language_loop.token_to_col
        eos=cols[core.eos_token_id]
        with core.evaluation_context(strict_content=True):
            settle=settle_quiet(core,QuietPolicy(8,.10));charge(settle['physical_ticks']);prepared=_identity(core);witness=protected_witness(core)
            for mode in modes:
                rows=[];conditionals=[]
                for p in pairs:
                    d=by[p.pair_id];s,rs=_capture_side(core,p.stop,d,mode,charge,remaining)
                    if _identity(core)!=prepared:raise RuntimeError('STOP capture failed rollback')
                    g,rg=_capture_side(core,p.go,d,mode,charge,remaining)
                    if _identity(core)!=prepared:raise RuntimeError('GO capture failed rollback')
                    delta={k:difference(s[k],g[k]) for k in STAGES}
                    row=dict(pair_id=p.pair_id,family_id=p.family_id,group='train' if p in train else 'fresh',stages=delta)
                    c=cols[d['go_answer_ids'][d['position']]]
                    both=rs['eventful'] and rg['eventful'];native=None
                    if both:
                        v=W[:,eos]-W[:,c];dx=delta['decoder'];a=float(s['decoder']@v);b=float(-g['decoder']@v)
                        n=float(np.linalg.norm(dx)*np.linalg.norm(v))
                        ss=float(s['logits'][eos]-np.max(np.delete(s['logits'],eos)))
                        gg=float(g['logits'][c]-np.max(np.delete(g['logits'],c)))
                        native=dict(stop_pair_margin=a,go_pair_margin=b,delta_dot_w=float(dx@v),
                                    delta_alignment=float(dx@v)/n if n>1e-12 else None,
                                    stop_full_margin=ss,go_full_margin=gg,both_full_correct=ss>0 and gg>0,
                                    both_eos_signs=rs['eos_margin']>0 and rg['eos_margin']<0)
                    conditionals.append(dict(pair_id=p.pair_id,family_id=p.family_id,group=row['group'],stop=rs,go=rg,both_eventful=both,native=native))
                    rows.append(row)
                geometry={k:coherence(rows,k) for k in STAGES}
                free={}
                for group,ps in (('train_probe',probe),('fresh',fresh),('old',old)):
                    if not ps:continue
                    cases=[c for p in ps for c in (p.stop,p.go)]
                    with core.evaluation_context(strict_content=True):ds=admit_forks(core,ps)
                    with context_transport_trial(core,ContextTransport()):
                        native=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,query_preparation_mode=mode,**remaining())
                    charge(native['physical_ticks'])
                    if _identity(core)!=prepared:raise RuntimeError('Free rollout failed exact restoration')
                    free[group]=dict(paired=score_fork_pairs(ds,native['rows']),case_receipts=[{k:r[k] for k in ('case_id','family_id','observed_output','surface_ids','decision_ids','finish_reason','eventless_decisions','completed_correct','physical_ticks')} for r in native['rows']])
                results[mode]=dict(geometry=geometry,conditional=conditionals,free=free,
                                   signed_differences=[dict(**{k:r[k] for k in ('pair_id','family_id','group')},stages={k:v.tolist() if v is not None else None for k,v in r['stages'].items()}) for r in rows])
            if protected_witness(core)!=witness:raise RuntimeError('Evaluation changed native weights/records')
    finally:exact()
    return dict(anchor_sha256=pinned,source_sha256=source,anchor_restored=True,physical_ticks=used,seconds=time.monotonic()-started,settled=settle,results=results)

def run_phase10(seed,*,arms=MODES):
    if type(seed) is not int or not 0<=seed<=2**32-1 or not arms or len(set(arms))!=len(arms) or any(m not in MODES for m in arms):raise ValueError('Bounded Phase X study')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,probe,previous_fresh=inventory();fresh=fresh_inventory()
        admit_forks(core,old+dev+reserve+fresh_pairs()+wave+previous_fresh+fresh)
        source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
        def restore(state,digest,tick):
            core.load_runtime_state(state,remove_missing_attributes=True)
            if _identity(core)!=digest or data_sha256(state)!=digest or int(core.chemistry.tick)!=tick or runtime_source_sha256()!=source:raise RuntimeError('Exact training origin not restored')
        try:
            make,indices=curriculum(core,old,2,'cam_phase6_train_synthetic')
            pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=0.,pilot=True)
            restore(initial,init,clock)
            pre,_=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=.5,plan=plan)
            _same_exposure(pilot,pre)
            old_state=core.export_runtime_state();old_sha=data_sha256(old_state);old_clock=int(core.chemistry.tick)
            make,indices=curriculum(core,wave,1,'cam_phase9_counterbalanced_train')
            pilot,plan=train_wave(core,make,indices,old_sha,source,'native',pilot=True)
            restore(old_state,old_sha,old_clock);results={}
            for arm in arms:
                trained,_=train_wave(core,make,indices,old_sha,source,arm,plan=plan)
                _same_exposure(pilot,trained)
                for a,b in zip(pilot['query_receipts'],trained['query_receipts'],strict=True):
                    if a['prep_tick_before']!=b['prep_tick_before']:raise RuntimeError('Actual prep input clock mismatch')
                e=evaluate(core,wave,probe,fresh,ARM_MODES[arm],old=old)
                results[arm]=dict(training=trained,evaluation=e,matched_schedule=True)
                restore(old_state,old_sha,old_clock)
        finally:restore(initial,init,clock)
        return dict(seed=seed,source_sha256=source,initial_sha256=init,initial_restored=True,old_sha256=old_sha,
                    old_training=pre,new_pilot=pilot,arms=results,train_family_ids=sorted({p.family_id for p in wave}),
                    fresh_family_ids=[p.family_id for p in fresh],release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(MODES));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase10(seed,arms=tuple(a.arms));f.append(r)
        print(seed,[(k,v['training']['updates'],[(m,g['geometry']['decoder']['groups']['fresh']['positive'],g['free']['fresh']['paired']['both_correct']) for m,g in v['evaluation']['results'].items()]) for k,v in r['arms'].items()],flush=True)
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='TINY_SYNTHETIC_ORDERED_DIRECTION_DIAGNOSTIC_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,allow_nan=False,indent=2)
if __name__=='__main__':main()
