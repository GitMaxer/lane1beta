"""Fresh-owner, paired native dwell-window diagnosis; no plastic intervention.

Uses the exact baseline experiment and native optional comparator telemetry.
The only active intervention is the registered full-window tick budget; all
other state is restored after every query. Never modifies native package,
initialization, thresholds, weights, chemistry, decoder, or chosen token.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import random
import tempfile
from time import perf_counter_ns

import numpy as np
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline

SEEDS=(13013,13017)
ARMS=('stock','hybrid','early_mix')
WINDOWS=(4,8,16,32)
HELD=baseline.A_HELD+baseline.B_HELD
COUNTS=('supra_count','qualifying_count','other_supra_blocker_count','metabolic_blocked_supra_count','nonfinite_count','cell_count','batch_size')


def require(ok,message):
    if not ok:
        raise RuntimeError(message)


def _numbers(x):
    return x.detach().cpu().contiguous().tolist()


def _frame(f):
    spikes=f.spikes_by_zone.detach().cpu().numpy()
    tags=None if f.mesh_final_source is None else f.mesh_final_source.detach().cpu().numpy()
    active=tuple(int(i) for i in f.active_zone_ids)
    observed=[]
    rows=f.refractory_dwell_by_zone or {}
    for i in active:
        r=rows.get(i)
        if r is None:
            observed.append(dict(zone=i,status='missing'))
            continue
        values={k:r.get(k) for k in COUNTS}
        valid=(r.get('valid') is True and r.get('tick_id')==f.tick_id and
               all(type(v) is int and v>=0 for k,v in values.items() if k!='cell_count') and
               (values['cell_count'] is None or (type(values['cell_count']) is int and values['cell_count']>=0)) and values['nonfinite_count']==0)
        observed.append(dict(zone=i,status='valid' if valid else 'invalid',tick=r.get('tick_id'),**values))
    nsp=np.count_nonzero(spikes,axis=(1,2)).tolist()
    if sum(nsp):
        kind='zonal_spike'
    elif not observed or any(r['status']!='valid' for r in observed):
        kind='unqualified_comparator'
    else:
        supra=sum(r['supra_count'] for r in observed)
        qual=sum(r['qualifying_count'] for r in observed)
        other=sum(r['other_supra_blocker_count'] for r in observed)
        meta=sum(r['metabolic_blocked_supra_count'] for r in observed)
        if qual+other!=supra or meta>supra:
            kind='inconsistent_comparator'
        elif meta:
            kind='metabolic_supra_blocker'
        elif not supra:
            kind='no_supra_threshold'
        elif qual and not other:
            kind='refractory_expiry_candidate'
        else:
            kind='other_supra_blocker'
    c=f.chemistry
    return dict(tick=int(f.tick_id),active=list(active),weights=_numbers(f.zone_weights),zone_spikes=nsp,
                mesh_zonal_tags=None if tags is None else int(np.count_nonzero(tags>=0)),
                mesh_recurrent_tags=None if tags is None else int(np.count_nonzero(tags==-2)),
                chemistry=None if c is None else dict(tick=int(c.tick_id),phase=str(c.phase),zone_state=_numbers(c.zone_state)),
                comparator=observed,classification=kind)


@contextmanager
def observed_windows(owner):
    """Owner-scoped enable of *existing* read-only telemetry with exact restore.

    This wrapper is inside baseline.scoped_native_readout's token interception;
    it observes actual completed native frames, not a surrogate simulation.
    Caller verifies capture parity independently on the same owner/query.
    """
    C=type(owner); L=type(owner.life); life=owner.life
    components=C._language_token_components; present=L.present
    results=[]
    @wraps(present)
    def p(self,core,*args,**kw):
        if self is life and core is owner:
            kw['capture_refractory_dwell']=True
        return present(self,core,*args,**kw)
    @wraps(components)
    def c(self,q_vec,prefix,pos,*args,**kw):
        out=components(self,q_vec,prefix,pos,*args,**kw)
        if self is owner:
            results.append(dict(position=int(pos),frames=[_frame(f) for f in out[1].zone_event_frames]))
        return out
    L.present=p;C._language_token_components=c
    try:
        yield results
    finally:
        C._language_token_components=components;L.present=present


def signature(r):
    # Causal parity for capture only. Ignore ephemeral receipt IDs and timing.
    return (r['tokens'],r['finish_reason'],r['ticks'],r['ca3_query'],
            [(t['position'],t['tick_start'],t['tick_end'],t['frames'],t['mesh_event']) for t in r['physical']],
            [(x['position'],x['base'],x['effective'],x['passes']) for x in r['readout']])


def _first(row):
    if not row['physical']:
        return dict(first_event=False,first_time=None,zero_zonal=True,classes={})
    first=row['physical'][0]; frames=row['telemetry'][0]['frames']
    k=[f['tick']-first['tick_start'] for f in frames if sum(f['zone_spikes'])]
    return dict(first_event=bool(first['mesh_event']),first_time=min(k) if k else None,
                zero_zonal=not bool(k),classes=dict(Counter(f['classification'] for f in frames)))


def evaluate(owner,provider,mode,key,mapping,window):
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    before=capture_native_checkpoint(owner); old=owner.life.cfg.ticks_per_token
    try:
        owner.life.cfg.ticks_per_token=window
        with observed_windows(owner) as telemetry:
            r=baseline._run_free(owner,provider,mode,key,mapping)
        require(len(telemetry)==len(r['physical']),'token telemetry count mismatch')
        for p,t in zip(r['physical'],telemetry):
            require(p['position']==t['position'] and [x['tick'] for x in t['frames']]==[x['tick'] for x in p['frames']], 'telemetry clock mismatch')
            require(p['ticks']==window,'not a full preregistered dwell window')
            require([sum(f['zone_spikes'][i] for f in t['frames']) for i in range(len(p['zone_spikes']))]==p['zone_spikes'],'telemetry spike count mismatch')
        r['telemetry']=telemetry; r['window']=window; r['first']=_first(r)
    finally:
        owner.life.cfg.ticks_per_token=old
    require(capture_native_checkpoint(owner)==before,'post-window state mismatch')
    return r


def summarize(groups):
    rows=[]
    for w in WINDOWS:
        for mode in ARMS:
            rs=[r for g in groups if g['mode']==mode for r in g['probes'] if r['window']==w]
            c=Counter()
            for r in rs: c.update(r['first']['classes'])
            rows.append(dict(mode=mode,window=w,n=len(rs),first_event=sum(r['first']['first_event'] for r in rs),
                            no_zonal=sum(r['first']['zero_zonal'] for r in rs),exact=sum(r['exact'] for r in rs),
                            eos=sum(r['natural_eos'] for r in rs),ticks=sum(r['ticks'] for r in rs),
                            class_counts=dict(c),first_spike_offsets=[r['first']['first_time'] for r in rs],
                            wall_ns=sum(r['elapsed_ns'] for r in rs)))
    return rows


def campaign():
    import torch
    from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
    from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
    torch.set_num_threads(1); groups=[]; t0=perf_counter_ns()
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}))
        (root/'merges.txt').write_text('#version: 0.2\n')
        for seed in SEEDS:
            mapping=tuple(map(int,np.random.default_rng(seed+581).permutation([6,7])))
            birth=None
            for mode in ARMS:
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                owner=fixture.owner(seed,root);owner.ba44_syntax_enabled=True
                owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
                owner.life.cfg.ticks_per_token=4;owner.life.cfg.language_full_window=True
                initial=capture_native_checkpoint(owner); weight=fixture.weight_sha(owner)
                if birth is None:birth=(initial,weight)
                else:require(birth==(initial,weight),'mismatched initial native owners')
                provider=None if mode=='stock' else baseline.SourceProvider(owner,seed,mode)
                train=[]; wave=0; stage_a=[]
                for stage,keys in (('A',baseline.A_TRAIN),('B',baseline.B_TRAIN)):
                    for rep in range(baseline.EPOCHS[stage]):
                        rng=np.random.default_rng(seed+rep+(1000 if stage=='B' else 0))
                        for ix in rng.permutation(len(keys)):
                            wave+=1
                            row=baseline._train_lesson(owner,provider,mode,keys[int(ix)],mapping,wave,stage)
                            train.append(dict(stage=stage,**row))
                    if stage=='A':
                        stage_a=[baseline._run_free(owner,provider,mode,key,mapping) for key in baseline.A_HELD]
                frozen=capture_native_checkpoint(owner)
                # Capture-only parity controls cannot influence any trained state.
                control=baseline._run_free(owner,provider,mode,HELD[0],mapping)
                probes=[]
                plan=[(w,k) for k in HELD for w in WINDOWS]
                rng=np.random.default_rng(seed+2309)
                for ix in rng.permutation(len(plan)):
                    w,k=plan[int(ix)];probes.append(evaluate(owner,provider,mode,k,mapping,w))
                ref=next(r for r in probes if r['window']==4 and r['prompt']==control['prompt'])
                require(signature(ref)==signature(control),'comparator capture changed native output/frames')
                require(capture_native_checkpoint(owner)==frozen,'frozen source leaked')
                groups.append(dict(seed=seed,mode=mode,initial_sha=initial.state['runtime_sha256'],weight_sha=weight,
                                   source_sha=frozen.state['runtime_sha256'],train=train,stage_a=stage_a,
                                   capture_control=control,capture_parity=True,probes=probes,rollback=True))
    require(len({g['weight_sha'] for g in groups})==len(SEEDS),'seed weight fingerprints not independent')
    return dict(schema='decoupled_hdc_event_readiness.v1',origin='actual_cpu_flat',production_enabled=False,
                scope='fresh tiny 2x32 owners, nine-token vocabulary, same trained snapshot per dwell; independent of prior seeds',
                seeds=list(SEEDS),modes=list(ARMS),windows=list(WINDOWS),native_skills_qualified=0,
                primary_ticks=sum(r['ticks'] for g in groups for r in g['train']+g['stage_a']+g['probes']+[g['capture_control']]),
                elapsed_ns=perf_counter_ns()-t0,aggregate=summarize(groups),groups=groups)


def main():
    p=argparse.ArgumentParser();p.add_argument('--native',action='store_true');a=p.parse_args()
    if not a.native:p.error('explicit disposable native opt-in required')
    print(json.dumps(campaign(),allow_nan=False,separators=(',',':')),flush=True)

if __name__=='__main__':main()
