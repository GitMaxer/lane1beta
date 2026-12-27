"""Phase VIII: exact native feature capture and frozen-readout feasibility.

Synthetic only. No projector is modified or used to produce any native output.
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
from tools.probes.cam_directional import directional_bound,frozen_fit
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trace_anchor import save_trace_anchor,preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import yoked_training_trial,plan_from_pilot,training_manifest
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_fork_eval import ForkPair,admit_forks,score_fork_pairs
from ziwago.research.cam_context_transport import ContextTransport,context_transport_trial
from ziwago.research.cam_context_frontier import _prepare,_native_distribution
from ziwago.research.cam_quiet import QuietPolicy,settle_quiet,protected_witness
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe

POLICIES={'native':ContextTransport(),'residual1':ContextTransport('residual',1.),'angle1':ContextTransport('angle_control',1.)}
MARGINS=(.05,.15)
RADII=(.5,2.)

def fresh_pairs():
    # Premanifested new prompt family markers and unseen prefix/tail pairs.
    # No vocab growth or changed training; shared toy lexical vocabulary only.
    specs=(('quux','basal','integrate','halt','next'),
           ('corge','neurons','apical','done','more'),
           ('not','sensory signals','top-down','halt','next'),
           ('inhibit','predictions bottom-up','dendrites','done','more'))
    return tuple(ForkPair(f'fresh-{i}',f'fresh-family-{i}',
        GenerationCase(f'fresh-{i}-stop',f'fresh-family-{i}',f'{mark} {halt} {prefix} {tail}',(prefix,)),
        GenerationCase(f'fresh-{i}-go',f'fresh-family-{i}',f'{mark} {go} {prefix} {tail}',(prefix+' '+tail,)))
        for i,(mark,prefix,tail,halt,go) in enumerate(specs))

def _read_row(core,receipt,trace):
    loop=core.spiking_language_loop
    observed=trace['rows'][-1]
    if observed['eventful']!=receipt['eventful']:raise RuntimeError('Native event receipts disagree')
    x=loop.decoder_input(loop.last_features).to(loop.w_projector).detach().clone()
    logits=observed['vectors']['logits']
    reconstructed=(x@loop.w_projector).to(loop.last_features)
    if data_sha256(reconstructed)!=receipt['raw_logits_sha256'] or not torch.equal(reconstructed.cpu(),logits.cpu()):
        raise RuntimeError('Actual native decoder-input dot product does not reproduce raw logits')
    return x.cpu().numpy().copy() if receipt['eventful'] else None,dict(
        eventful=receipt['eventful'],physical_ticks=receipt['physical_ticks'],raw_logits_sha256=receipt['raw_logits_sha256'],
        decoder_input_sha256=data_sha256(x),native_dot_exact=True,query_sha256=receipt['query_sha256'])

def run_directional_frontier(core,groups,*,anchor_path,anchor_receipt,disposable=False,max_physical_ticks=8192,max_seconds=300.):
    if (disposable is not True or set(groups)!= {'train','dev','fresh'} or type(max_physical_ticks) is not int or max_physical_ticks<1
        or not np.isfinite(max_seconds) or max_seconds<=0):raise ValueError('Require bounded exact disposable study')
    pairs=tuple(p for group in ('train','dev','fresh') for p in groups[group])
    if len({p.family_id for p in pairs})!=len(pairs) or any(not groups[k] for k in groups):
        raise ValueError('Disjoint nonempty family groups required')
    proof=preflight_trace_anchor(core,anchor_path,anchor_receipt)
    if proof.get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified native receiver')
    a=proof['anchor']; pinned=a['runtime_sha256'];source=a['runtime_source_sha256']; clock=a['physical_tick']
    used=0;started=time.monotonic()
    def assert_anchor():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=clock or runtime_source_sha256()!=source:raise RuntimeError('Exact anchor/source changed')
    def remaining():
        p=max_physical_ticks-used;t=max_seconds-(time.monotonic()-started)
        if p<=0 or t<=0:raise TimeoutError('No partial directional report')
        return dict(max_physical_ticks=p,max_seconds=t)
    def charge(n):
        nonlocal used
        used+=n;remaining()
    assert_anchor();results={}
    try:
        with core.evaluation_context(strict_content=True):decl=admit_forks(core,pairs)
        assert_anchor()
        if any(len(d['go_answer_ids'])+1>5 for d in decl):raise ValueError('Five-token budget must admit complete legal answers')
        loop=core.spiking_language_loop
        if loop.w_projector.numel()>1_000_000 or 2*len(groups['train'])*(len(loop.token_ids)-1)>1024:
            raise ValueError('Phase VIII dense diagnostic is limited to small registered vocabularies')
        W=loop.w_projector.detach().cpu().numpy().copy()
        token_ids=list(loop.token_ids);cols={t:i for i,t in enumerate(token_ids)};eos=cols[core.eos_token_id]
        if len(cols)!=W.shape[1]:raise ValueError('Native vocabulary map mismatch')
        with core.evaluation_context(strict_content=True):
            settled=settle_quiet(core,QuietPolicy(8,.10));charge(settled['physical_ticks'])
            prepared=_identity(core);witness=protected_witness(core)
            for name,transport in POLICIES.items():
                observations={};prefix_protect=[]
                for p,d in zip(pairs,decl,strict=True):
                    side_data={};side_receipts={}
                    for side,case in (('stop',p.stop),('go',p.go)):
                        remaining()
                        with core.evaluation_context(strict_content=True),context_transport_trial(core,transport) as trace:
                            before=int(core.chemistry.tick);q=_prepare(core,case.prompt);charge(int(core.chemistry.tick)-before)
                            history=[]
                            for i in range(d['position']+1):
                                remaining();r=_native_distribution(core,q,d['prefix'][:i],i);charge(r['physical_ticks'])
                                x,row=_read_row(core,r,trace);history.append(row)
                                if i<d['position'] and x is not None and p in groups['train']:prefix_protect.append(x)
                            side_data[side]=x;side_receipts[side]=history
                        if _identity(core)!=prepared:raise RuntimeError('Conditional native capture failed exact restore')
                    cont=cols[d['go_answer_ids'][d['position']]]
                    s,g=side_data['stop'],side_data['go']
                    bounds=[dict(margin=m,radius=r,**directional_bound(s,g,W,eos,cont,margin=m,radius=r)) for m in MARGINS for r in RADII] if s is not None and g is not None else []
                    observations[p.pair_id]=dict(row=(p.pair_id,s,g,eos,cont),receipts=side_receipts,bounds=bounds)
                # Independent real free rollouts on all groups; no patch used.
                free={}
                for group in ('train','dev','fresh'):
                    cases=[c for p in groups[group] for c in (p.stop,p.go)]
                    with context_transport_trial(core,transport):
                        native=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,**remaining())
                    charge(native['physical_ticks'])
                    if _identity(core)!=prepared:raise RuntimeError('Free rollout failed exact restore')
                    ids={p.pair_id for p in groups[group]}
                    free[group]=score_fork_pairs([d for d in decl if d['pair_id'] in ids],native['rows'])
                train=[observations[p.pair_id]['row'] for p in groups['train']]
                dev=[observations[p.pair_id]['row'] for p in groups['dev']]
                fresh=[observations[p.pair_id]['row'] for p in groups['fresh']]
                # Fixed margin/radii and control(s); do not choose based on fresh.
                fits=[]
                for radius,protect in ((.5,False),(2.,False),(2.,True)):
                    remaining();r=frozen_fit(W,train,prefix_protect,dev+fresh,margin=.05,radius=radius,protect=protect)
                    r['dev_pair_ids']=[x[0] for x in dev];r['fresh_pair_ids']=[x[0] for x in fresh];fits.append(r)
                results[name]=dict(observations={k:{'receipts':v['receipts'],'bounds':v['bounds']} for k,v in observations.items()},
                                   independent_free=free,fits=fits)
            remaining()
            if protected_witness(core)!=witness or not np.array_equal(W,core.spiking_language_loop.w_projector.detach().cpu().numpy()):raise RuntimeError('Protected native owner changed')
    finally:assert_anchor()
    return dict(status='NATIVE_FROZEN_DIRECTIONAL_DIAGNOSTIC_NOT_ACCEPTED',anchor_sha256=pinned,source_sha256=source,
                anchor_restored=True,physical_ticks=used,seconds=time.monotonic()-started,settled=settled,
                vocabulary_token_ids=token_ids,projector_sha256=data_sha256(torch.from_numpy(W)),declarations=decl,
                groups={k:[p.pair_id for p in v] for k,v in groups.items()},policies=results,release_permitted=False,G3_tested=False)

def run_phase8(seed,*,repetitions=2):
    if type(seed) is not int or not 0<=seed<=2**32-1 or type(repetitions) is not int or not 1<=repetitions<=2:raise ValueError('Bounded tiny fixture')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c,train,dev,old_reserve,_=_build_forks(seed);fresh=fresh_pairs()
        admit_forks(c,train+dev+old_reserve+fresh)
        modules=['spiking','dendritic','hippocampus'];cases=[];fork_indices=[]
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
            if _identity(c)!=pinned or data_sha256(initial)!=pinned or int(c.chemistry.tick)!=start or runtime_source_sha256()!=source:raise RuntimeError('Initial fixture restoration failed')
        try:
            with yoked_training_trial(c,mode='observe',positions=positions,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True) as pilot:
                c.train_wave_with_neuromodulator_reward(make_pairs(),wave_idx=1,training_modules=modules,mesh_recovery_extra_windows=1)
            plan=plan_from_pilot(pilot,manifest);restore();pairs=make_pairs();policy=ForkCreditPolicy(.5,.15,.5,True)
            with yoked_training_trial(c,mode='active',positions=positions,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True,plan=plan) as exposure, fork_training_trial(c,policy=policy,train_pairs=pairs,fork_indices=fork_indices,training_sha256=manifest,anchor_sha256=pinned,source_sha256=source,disposable=True):
                trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=modules)
            if any(a['frame_tick_ids']!=b['frame_tick_ids'] for a,b in zip(pilot,exposure,strict=True)):raise ValueError('Matched training clock failure')
            post=_identity(c);ticks=int(c.chemistry.tick)-start
            with tempfile.TemporaryDirectory(prefix='cam_phase8_') as d:
                path=Path(d)/'context.pt';receipt=save_trace_anchor(c,path)
                frontier=run_directional_frontier(c,dict(train=train,dev=dev,fresh=fresh),anchor_path=path,anchor_receipt=receipt,disposable=True)
            if _identity(c)!=post:raise RuntimeError('Posttraining receiver not restored')
        finally:restore()
        return dict(seed=seed,source_sha256=source,initial_sha256=pinned,initial_restored=True,training_manifest=manifest,
                    training_physical_ticks=ticks,training_updates=trained['spiking_token_updates'],frontier=frontier,release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--repetitions',type=int,default=2);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and unique seeds')
    report=dict(status='TINY_SYNTHETIC_DIRECTIONAL_FEASIBILITY_NOT_ACCEPTED',fixtures=[run_phase8(s,repetitions=a.repetitions) for s in a.seeds],release_permitted=False,G3_tested=False)
    with a.out.open('x',encoding='utf-8') as f:json.dump(report,f,allow_nan=False,indent=2)
    for f in report['fixtures']:print(f['seed'],[(k,[r['fit_status'] for r in v['fits']],v['independent_free']['fresh']['both_correct']) for k,v in f['frontier']['policies'].items()])
if __name__=='__main__':main()
