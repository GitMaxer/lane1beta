"""Matched native context training, transfer, and old-family retention study."""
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
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trace_anchor import save_trace_anchor,preflight_trace_anchor
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.research.cam_yoked_training import ExposurePlan,yoked_training_trial,plan_from_pilot,training_manifest
from ziwago.research.cam_fork_credit import ForkCreditPolicy,fork_training_trial
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_fork_eval import ForkPair,admit_forks,score_fork_pairs
from ziwago.research.cam_context_transport import ContextTransport,context_transport_trial
from ziwago.research.cam_context_frontier import _prepare,_native_distribution
from ziwago.research.cam_quiet import QuietPolicy,settle_quiet,protected_witness
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe

POLICIES={'native':ContextTransport(),'residual1':ContextTransport('residual',1.),'angle1':ContextTransport('angle_control',1.)}
ARMS={'native_ce':('native',0.),'native_contrast':('native',.5),'residual_contrast':('residual1',.5),'angle_contrast':('angle1',.5),'residual_rehearsal':('residual1',.5)}
MODULES=['spiking','dendritic','hippocampus']

def _pair(family,label,marker,prefix,tail,cues,late=False):
    a=prefix+' '+tail
    def prompt(cue):return f'{marker} {a} {cue}' if late else f'{marker} {cue} {a}'
    return ForkPair(label,family,GenerationCase(label+'-stop',family,prompt(cues[0]),(prefix,)),
                    GenerationCase(label+'-go',family,prompt(cues[1]),(a,)))

def inventory():
    # For every new training family both cue word forms and positions occur;
    # counterbalance which comes first across families. Both sides share
    # lexical content and length, differing in the legal action cue only.
    specs=(('cuefam4','basal','signals'),('cuefam5','neurons','top-down'),
           ('cuefam6','sensory signals','inhibit'),('cuefam7','predictions bottom-up','integrate'),
           ('cuefam8','apical','neurons'),('cuefam9','dendrites','predictions'))
    wave=[];probe=[]
    for i,(marker,prefix,tail) in enumerate(specs):
        fam=f'novel-train-{i}'
        for j in range(2):
            pair=_pair(fam,f'{fam}-{j}',marker,prefix,tail,('halt','next') if (i+j)%2==0 else ('done','more'),bool(j))
            wave.append(pair)
            if j==0:probe.append(pair)
    # No fresh prompt in prior phases or in either training wave. Marker
    # combinations are unused, plus novel answer combinations. Same fixed
    # small lexical vocabulary; not a new domain or semantic benchmark.
    fresh_specs=(('quux corge','basal','top-down'),('corge quux','apical','signals'),
                 ('not inhibit','neurons','inhibit'),('inhibit not','sensory signals','predictions'))
    fresh=tuple(_pair(f'ix-fresh-{i}',f'ix-fresh-{i}',marker,prefix,tail,('halt','next') if i%2==0 else ('done','more'),bool(i%2))
                for i,(marker,prefix,tail) in enumerate(fresh_specs))
    return tuple(wave),tuple(probe),fresh

def rehearsal_inventory(core,wave,old):
    """Replace second cue variants of four families by length-matched old
    forks. Equal physical exposure and token count, not equal new data dose."""
    if len(wave)!=12 or len(old)!=4:raise ValueError('Fixed rehearsal inventory')
    result=list(wave)
    for i,p in enumerate(old):
        j=2*i+1
        if [len(core.encode_text(c.accepted[0])) for c in (p.stop,p.go)]!=[len(core.encode_text(c.accepted[0])) for c in (wave[j].stop,wave[j].go)]:
            raise ValueError('Rehearsal response lengths must match replaced slots')
        result[j]=p
    return tuple(result)


def curriculum(core,pairs,repetitions,source_label):
    cases=[];fork_indices=[]
    for rep in range(repetitions):
        for i,p in enumerate(pairs if rep%2==0 else reversed(pairs)):
            k=len(cases)
            if (i+rep)%2==0:cases.extend((p.stop,p.go));fork_indices.append((k,k+1))
            else:cases.extend((p.go,p.stop));fork_indices.append((k+1,k))
    def make():return [TokenizedDialogPair(source_label,core.encode_text(c.prompt),core.encode_text(c.accepted[0]),2.5,split='train') for c in cases]
    return make,fork_indices

def _wave(core,make,indices,wave_idx,anchor,source,*,policy,contrast,plan=None,pilot=False):
    pairs=make();manifest=training_manifest(pairs,MODULES,wave_idx,'native')
    positions=tuple(p for x in pairs for p in range(len(x.response_ids)+1));start=int(core.chemistry.tick)
    with yoked_training_trial(core,mode='observe' if pilot else 'active',positions=positions,training_sha256=manifest,
            anchor_sha256=anchor,source_sha256=source,disposable=True,plan=plan) as physical, training_transport_trial(core,policy=policy,train_pairs=pairs,
            training_sha256=manifest,anchor_sha256=anchor,source_sha256=source,disposable=True) as queries, fork_training_trial(core,
            policy=ForkCreditPolicy(contrast,.15,.5,True),train_pairs=pairs,fork_indices=indices,training_sha256=manifest,
            anchor_sha256=anchor,source_sha256=source,disposable=True) as credit:
        result=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave_idx,training_modules=MODULES,**({'mesh_recovery_extra_windows':1} if pilot else {}))
    return dict(manifest=manifest,physical_ticks=int(core.chemistry.tick)-start,updates=result['spiking_token_updates'],
                query_receipts=queries,physical_receipts=physical,credit_receipts=credit),plan_from_pilot(physical,manifest) if pilot else None

def _same_exposure(pilot,arm):
    if (pilot['physical_ticks']!=arm['physical_ticks']
        or [r['frame_tick_ids'] for r in pilot['physical_receipts']]!=[r['frame_tick_ids'] for r in arm['physical_receipts']]
        or [(r['tick_before'],r['tick_after']) for r in pilot['query_receipts']]!=[(r['tick_before'],r['tick_after']) for r in arm['query_receipts']]):
        raise RuntimeError('Native preparation or token physical schedule is not matched')

def evaluate(core,groups,modes,*,max_seconds=300.,max_physical_ticks=8192):
    # Preflight private exact disposable anchor before each evaluation frontier.
    source=runtime_source_sha256();pinned=_identity(core);clock=int(core.chemistry.tick);used=0;started=time.monotonic()
    def exact():
        if _identity(core)!=pinned or int(core.chemistry.tick)!=clock or runtime_source_sha256()!=source:raise RuntimeError('Evaluation anchor changed')
    def remaining():
        t=max_seconds-(time.monotonic()-started);p=max_physical_ticks-used
        if t<=0 or p<=0:raise TimeoutError('No partial native Phase IX evaluation')
        return dict(max_seconds=t,max_physical_ticks=p)
    def charge(n):
        nonlocal used
        used+=n;remaining()
    with tempfile.TemporaryDirectory(prefix='cam_phase9_') as d:
        path=Path(d)/'fixture.pt';receipt=save_trace_anchor(core,path)
        if preflight_trace_anchor(core,path,receipt).get('status')!='EXACT_ANCHOR_VERIFIED':raise ValueError('Unverified evaluation anchor')
    results={}
    try:
        pairs=tuple(p for v in groups.values() for p in v)
        with core.evaluation_context(strict_content=True):decl=admit_forks(core,pairs)
        exact();by={d['pair_id']:d for d in decl}
        with core.evaluation_context(strict_content=True):
            settle=settle_quiet(core,QuietPolicy(8,.10));charge(settle['physical_ticks'])
            prepared=_identity(core);witness=protected_witness(core)
            for mode in modes:
                arm={};policy=POLICIES[mode]
                for group,ps in groups.items():
                    ds=[by[p.pair_id] for p in ps];cases=[c for p in ps for c in (p.stop,p.go)]
                    with context_transport_trial(core,policy):
                        free=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,**remaining())
                    charge(free['physical_ticks'])
                    if _identity(core)!=prepared:raise RuntimeError('Native free did not restore prepared anchor')
                    # Conditional reference-prefix scores are separately labeled;
                    # count all native legal target positions, including EOS.
                    conditional=[]
                    for p,d in zip(ps,ds,strict=True):
                        item=dict(pair_id=p.pair_id,family_id=p.family_id)
                        for side,case in (('stop',p.stop),('go',p.go)):
                            with core.evaluation_context(strict_content=True),context_transport_trial(core,policy) as trace:
                                before=int(core.chemistry.tick);q=_prepare(core,case.prompt);charge(int(core.chemistry.tick)-before)
                                ids=core.encode_text(case.accepted[0])+[core.eos_token_id];rows=[]
                                for pos,target in enumerate(ids):
                                    remaining();r=_native_distribution(core,q,ids[:pos],pos);charge(r['physical_ticks'])
                                    x,raw=_read_row(core,r,trace);scores=trace['rows'][-1]['vectors']['logits'];cols=core.spiking_language_loop.token_to_col
                                    col=cols[target];others=scores.clone();others[col]=-torch.inf
                                    row=dict(**raw,target=target,position=pos,margin=float(scores[col]-others.max()) if x is not None else None,
                                            winner=int(core.spiking_language_loop.token_ids[int(scores.argmax())]) if x is not None else None,
                                            eos_margin=r['raw_eos']['eos_margin'] if r['eventful'] else None)
                                    rows.append(row)
                            if _identity(core)!=prepared:raise RuntimeError('Reference-prefix localization did not restore')
                            item[side]=rows
                        s,g=item['stop'][d['position']],item['go'][d['position']]
                        item['both_forks_eventful']=s['eventful'] and g['eventful']
                        item['both_fork_signs']=bool(s['eos_margin']>0 and g['eos_margin']<0) if item['both_forks_eventful'] else None
                        item['both_fork_full_vocab_correct']=bool(s['margin']>0 and g['margin']>0) if item['both_forks_eventful'] else None
                        conditional.append(item)
                    all_rows=[r for item in conditional for side in ('stop','go') for r in item[side]]
                    arm[group]=dict(free=score_fork_pairs(ds,free['rows']),free_case_receipts=[{k:r[k] for k in ('case_id','family_id','observed_output','surface_ids','decision_ids','finish_reason','eventless_decisions','completed_correct','physical_ticks')} for r in free['rows']],
                        conditional=dict(pairs=len(conditional),both_eventful=sum(x['both_forks_eventful'] for x in conditional),
                            both_signs=sum(x['both_fork_signs'] is True for x in conditional),
                            both_full_vocab_correct=sum(x['both_fork_full_vocab_correct'] is True for x in conditional),
                            positions=len(all_rows),eventful_positions=sum(r['eventful'] for r in all_rows),
                            correct_positions=sum(r['margin'] is not None and r['margin']>0 for r in all_rows),rows=conditional))
                results[mode]=arm
            if protected_witness(core)!=witness:raise RuntimeError('Evaluation mutated protected owner')
    finally:exact()
    return dict(anchor_sha256=pinned,source_sha256=source,restored=True,physical_ticks=used,seconds=time.monotonic()-started,settled=settle,results=results)

def retention_delta(before,after):
    """Same old family/case, same inference policy. No unavailable score
    is counted as a margin; losses of event availability are explicit."""
    b={r['case_id']:r for r in before['free_case_receipts']}
    a={r['case_id']:r for r in after['free_case_receipts']}
    if set(b)!=set(a):raise ValueError('Old case inventory changed')
    free_rows=[dict(case_id=k,before=b[k]['completed_correct'],after=a[k]['completed_correct'],
                    before_output=b[k]['observed_output'],after_output=a[k]['observed_output']) for k in b]
    def positions(group):
        return {(r['pair_id'],side,v['position']):v for r in group['conditional']['rows'] for side in ('stop','go') for v in r[side]}
    bp,ap=positions(before),positions(after)
    if set(bp)!=set(ap) or any(bp[k]['target']!=ap[k]['target'] for k in bp):raise ValueError('Old native position inventory changed')
    rows=[]
    for k in bp:
        r,t=bp[k],ap[k];both=r['eventful'] and t['eventful']
        rows.append(dict(pair_id=k[0],side=k[1],position=k[2],target=r['target'],before_eventful=r['eventful'],after_eventful=t['eventful'],
                         before_margin=r['margin'],after_margin=t['margin'],delta=t['margin']-r['margin'] if both else None))
    matched=[r for r in rows if r['delta'] is not None]
    return dict(cases=len(free_rows),free_before=sum(r['before'] for r in free_rows),free_after=sum(r['after'] for r in free_rows),
                free_lost=sum(r['before'] and not r['after'] for r in free_rows),free_gained=sum(not r['before'] and r['after'] for r in free_rows),
                free_rows=free_rows,positions=len(rows),both_eventful=len(matched),
                event_lost=sum(r['before_eventful'] and not r['after_eventful'] for r in rows),
                event_gained=sum(not r['before_eventful'] and r['after_eventful'] for r in rows),
                margin_correct_lost=sum(r['before_margin']>0 and r['after_margin']<=0 for r in matched),
                margin_correct_gained=sum(r['before_margin']<=0 and r['after_margin']>0 for r in matched),
                mean_margin_delta=sum(r['delta'] for r in matched)/len(matched) if matched else None,position_rows=rows)


def run_phase9(seed,*,arms=tuple(ARMS),repetitions=1):
    if type(seed) is not int or not 0<=seed<=2**32-1 or type(repetitions) is not int or repetitions not in (1,2) or not arms or len(set(arms))!=len(arms) or any(a not in ARMS for a in arms):raise ValueError('Bounded Phase IX')
    rng=random.getstate();npr=np.random.get_state();tr=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        core,old,dev,reserve,_=_build_forks(seed);wave,new_probe,fresh=inventory()
        admit_forks(core,old+dev+reserve+fresh_pairs()+wave+fresh)
        source=runtime_source_sha256();initial=core.export_runtime_state();init=data_sha256(initial);clock=int(core.chemistry.tick)
        def restore(state,digest,tick):
            core.load_runtime_state(state,remove_missing_attributes=True)
            if _identity(core)!=digest or data_sha256(state)!=digest or int(core.chemistry.tick)!=tick or runtime_source_sha256()!=source:raise RuntimeError('Exact training origin not restored')
        try:
            # One common old-learning wave. Pilot selects only physical cadence;
            # it is rolled back, and protected old-history baseline measured
            # after actual common native learning, not from initialization.
            make,indices=curriculum(core,old,2,'cam_phase6_train_synthetic')
            pilot,plan=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=0.,pilot=True)
            restore(initial,init,clock)
            pre,_=_wave(core,make,indices,1,init,source,policy=POLICIES['native'],contrast=.5,plan=plan)
            _same_exposure(pilot,pre)
            old_state=core.export_runtime_state();old_sha=data_sha256(old_state);old_clock=int(core.chemistry.tick)
            baseline=evaluate(core,{'old':old},tuple(POLICIES))
            if _identity(core)!=old_sha:raise RuntimeError('Baseline did not restore old anchor')
            make,indices=curriculum(core,wave,repetitions,'cam_phase9_counterbalanced_train')
            pilot,plan=_wave(core,make,indices,2,old_sha,source,policy=POLICIES['native'],contrast=.0,pilot=True)
            restore(old_state,old_sha,old_clock);results={}
            for arm in arms:
                mode,gain=ARMS[arm]
                arm_make,arm_indices,arm_plan=make,indices,plan
                if arm=='residual_rehearsal':
                    arm_make,arm_indices=curriculum(core,rehearsal_inventory(core,wave,old),repetitions,'cam_phase9_rehearsal_train')
                    pp=arm_make();pos=tuple(j for x in pp for j in range(len(x.response_ids)+1))
                    if pos!=plan.positions:raise RuntimeError('Rehearsal changes matched physical positions')
                    arm_plan=ExposurePlan(pos,plan.window_ticks,training_manifest(pp,MODULES,2,'native'))
                trained,_=_wave(core,arm_make,arm_indices,2,old_sha,source,policy=POLICIES[mode],contrast=gain,plan=arm_plan)
                _same_exposure(pilot,trained)
                # Cross inference modes for each exact trained receiver.
                modes=('native','residual1','angle1') if mode=='angle1' else ('native','residual1')
                e=evaluate(core,{'old':old,'new_train_probe':new_probe,'fresh':fresh},modes)
                retention={m:retention_delta(baseline['results'][m]['old'],e['results'][m]['old']) for m in modes}
                results[arm]=dict(train_mode=mode,contrast_gain=gain,retention=retention,matched_schedule=True,rehearsed_old_pairs=4*repetitions if arm=='residual_rehearsal' else 0,new_training_pair_instances=(8 if arm=='residual_rehearsal' else 12)*repetitions,training=trained,evaluation=e)
                restore(old_state,old_sha,old_clock)
        finally:restore(initial,init,clock)
        return dict(seed=seed,source_sha256=source,initial_sha256=init,initial_restored=True,old_sha256=old_sha,old_training=pre,
                    old_baseline=baseline,novel_pilot=pilot,arms=results,train_family_ids=sorted({p.family_id for p in wave}),
                    fresh_family_ids=[p.family_id for p in fresh],release_permitted=False,G3_tested=False)
    finally:
        random.setstate(rng);np.random.set_state(npr);torch.random.set_rng_state(tr);torch.set_num_threads(threads)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--arms',nargs='+',default=list(ARMS));p.add_argument('--repetitions',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Unused report, unique bounded seeds')
    f=[]
    for seed in a.seeds:
        r=run_phase9(seed,arms=tuple(a.arms),repetitions=a.repetitions);f.append(r)
        print(seed,[(k,v['training']['updates'],[(m,g['fresh']['free']['both_correct'],g['fresh']['conditional']['both_signs']) for m,g in v['evaluation']['results'].items()]) for k,v in r['arms'].items()],flush=True)
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='TINY_SYNTHETIC_MATCHED_CONTEXT_TRAINING_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,allow_nan=False,indent=2)
if __name__=='__main__':main()
