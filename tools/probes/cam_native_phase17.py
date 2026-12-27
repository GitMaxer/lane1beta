"""Adaptive CA3 window: disjoint synthetic bank seeds and actual native read."""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
import itertools,json
from pathlib import Path
import numpy as np
import torch

from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from ziwago.research.cam_adaptive_ca3 import AdaptiveCA3Rule,FEATURES,trajectory_features,fit_read_rule,adaptive_read_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.cam_native_ca3_frontier import _fixture,_ca3_receipt,_arm_metrics,_aggregate
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from ziwago.research.cam_fork_eval import admit_forks,score_fork_pairs
from tools.probes.cam_native_phase6 import _build_forks
from tools.probes.cam_native_phase9 import curriculum,_wave,_same_exposure,POLICIES
from ziwago.research.cam_quiet import QuietPolicy,settle_quiet
from ziwago.research.cam_stepwise import _identity

WIDTH=64
CELLS=tuple(itertools.product((8,16,32),(.10,.20,.30),(0.,.30)))
TRAIN=(11,23,37);DEV=(41,67);TEST=(71,83,97)
THRESHOLD=.95

def collect(seeds):
    rows=[]
    for load,noise,overlap in CELLS:
        for seed in seeds:
            trace,final,bank,cues,rec=_fixture(width=WIDTH,load=load,seed=seed,noise=noise,overlap=overlap,
                ach=1.,ado=0.,tick=0,ca3_steps=6,cue_gain=.1,unknown_count=8)
            x=trajectory_features(trace,float(load/WIDTH))
            y=((trace[1:,:load]>0)==(bank>0)[None]).mean(-1)
            rows.append(dict(cell=(load,noise,overlap),seed=seed,trace=trace,final=final,bank=bank,cues=cues,features=x,accuracy=y,receipt=rec))
    return rows

def split_ids(rows):
    return {i for r in rows for k in ('known_target_row_ids','unknown_row_ids') for i in r['receipt'][k]}

def selection(rows,steps):
    return sum(int(np.sum(r['accuracy'][np.minimum(steps,len(r['accuracy']))-1]*WIDTH)) for r in rows)

def fixed_fit(rows):
    return max(range(1,max(len(r['accuracy']) for r in rows)+1),key=lambda j:(selection(rows,j),-j))

def adaptive_accuracy(rows,rule):
    total=0;count=0;changed=0
    for r in rows:
        n=len(r['bank']);steps,rec=rule.choose(r['features'][:,:n])
        total+=int(np.sum(r['accuracy'][steps-1,np.arange(n)]*WIDTH));count+=n*WIDTH
        changed+=int(np.count_nonzero(steps!=rec['fallback_step']))
    return total,count,changed

def calibrate(train,dev):
    X=np.concatenate([r['features'][:,:len(r['bank'])].reshape(-1,len(FEATURES)) for r in train])
    y=np.concatenate([r['accuracy'].reshape(-1) for r in train])
    fixed=fixed_fit(dev);by_cell={cell:fixed_fit([r for r in dev if r['cell']==cell]) for cell in CELLS}
    candidates=[]
    for ridge in (.001,.01,.1,1.):
        base=fit_read_rule(X,y,ridge=ridge,fallback_step=fixed,advantage=0.)
        for advantage in (0.,.005,.02,.05):
            rule=replace(base,advantage=advantage);good,total,changed=adaptive_accuracy(dev,rule)
            candidates.append((good,-changed,ridge,advantage,rule,total))
    best=max(candidates,key=lambda x:(x[0],x[1],x[2],x[3]))
    return best[4],fixed,by_cell,dict(train_rows=len(X),dev_bits=best[5],dev_fixed_correct_bits=selection(dev,fixed),
        dev_adaptive_correct_bits=best[0],selected_ridge=best[2],selected_advantage=best[3],
        trials=[dict(ridge=c[2],advantage=c[3],correct_bits=c[0],changed_known=-c[1]) for c in candidates])

def native_owner(r):
    h=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=WIDTH,ca3_steps=6),seed=r['seed'])
    with torch.no_grad():
        for row in r['bank']:h.ca3_store(torch.from_numpy(row));h.reset_ca3_sequence()
    h._ach=1.;h.adenosine=0.;h.tick_n=0
    if _ca3_receipt(h)!=r['receipt']['owner_receipt']:raise RuntimeError('Exact independent native owner mismatch')
    return h

def constant(rule,step):
    return replace(rule,weight=(0.,)*len(FEATURES),fallback_step=step,advantage=0.)

def actual_read(h,rule,cues):
    prev=_ca3_receipt(h);rng=torch.random.get_rng_state().clone()
    outputs=[];records=[]
    with torch.no_grad(),adaptive_read_trial(h,rule,disposable=True) as trace:
        for q in cues:
            v=torch.from_numpy(q.copy());out=h.ca3_retrieve(v)
            receipt=trace[-1]
            if receipt['expected_binary_sha256']!=data_sha256(out) or h.ca3_metrics()['n_steps']!=receipt['selected_step']:
                raise RuntimeError('Selected native CA3 binary output mismatch')
            outputs.append(out.numpy().copy());records.append(dict(**receipt,metrics=h.ca3_metrics()))
    if _ca3_receipt(h)!=prev or not torch.equal(rng,torch.random.get_rng_state()):raise RuntimeError('Scoped read changed CA3 weight/clock/RNG')
    return np.stack(outputs),records

def test_capacity(test,rule,fixed,by_cell):
    out=[]
    for r in test:
        h=native_owner(r);arms={}
        for name,policy in (('adaptive',rule),('fixed_global',constant(rule,fixed)),('fixed_cell_dev',constant(rule,by_cell[r['cell']]))):
            binary,receipt=actual_read(h,policy,r['cues'])
            m=_arm_metrics(binary,r['bank'],r['cues'],THRESHOLD)
            steps=[x['selected_step'] for x in receipt];n=len(r['bank'])
            arms[name]=dict(metrics=m,steps=steps,mean_steps=float(np.mean(steps)),known_steps=steps[:n],receipts=receipt)
        native=r['final'];arms['nominal']=dict(metrics=_arm_metrics(native,r['bank'],r['cues'],THRESHOLD),mean_steps=float(len(r['trace'])-1))
        arms['cue']=dict(metrics=_arm_metrics(r['cues'],r['bank'],r['cues'],THRESHOLD),mean_steps=0.)
        out.append(dict(cell=r['cell'],seed=r['seed'],fixture=r['receipt'],arms=arms))
    return out

def language_probe(seed,rule,fixed):
    core,old,dev,reserve,_=_build_forks(seed);init=core.export_runtime_state();sha=data_sha256(init);clock=int(core.chemistry.tick);source=runtime_source_sha256()
    make,indices=curriculum(core,old,2,'cam_phase6_train_synthetic')
    def restore(state,digest,tick):
        core.load_runtime_state(state,remove_missing_attributes=True)
        if _identity(core)!=digest or int(core.chemistry.tick)!=tick:raise RuntimeError('Native language anchor failed rollback')
    try:
        pilot,plan=_wave(core,make,indices,1,sha,source,policy=POLICIES['native'],contrast=0.,pilot=True)
        restore(init,sha,clock)
        pre,_=_wave(core,make,indices,1,sha,source,policy=POLICIES['native'],contrast=.5,plan=plan);_same_exposure(pilot,pre)
        pinned=_identity(core);post_tick=int(core.chemistry.tick);owner=core.life.hippo.episodic
        pairs=dev+reserve;decl=admit_forks(core,pairs);cases=[c for p in pairs for c in (p.stop,p.go)]
        result={}
        for name,policy in (('nominal',None),('fixed_global',constant(rule,fixed)),('adaptive',rule)):
            with core.evaluation_context(strict_content=True):
                settle=settle_quiet(core,QuietPolicy(8,.10));prepared=_identity(core)
                if policy is None:
                    r=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,query_preparation_mode='consistent',max_physical_ticks=4096,max_seconds=180.)
                    observations=[]
                else:
                    with adaptive_read_trial(owner,policy,core=core,disposable=True) as observations:
                        r=run_native_generation_probe(core,cases,max_tokens=5,release_adaptation=True,detailed_delivery=True,query_preparation_mode='consistent',max_physical_ticks=4096,max_seconds=180.)
                if _identity(core)!=prepared:raise RuntimeError('Language free probe changed prepared anchor')
                result[name]=dict(free_pairs=score_fork_pairs(decl,r['rows']),physical_ticks=r['physical_ticks'],settled=settle,ca3_read_receipts=observations,
                    cases=[{k:v[k] for k in ('case_id','observed_output','completed_correct','finish_reason')} for v in r['rows']])
            if _identity(core)!=pinned or int(core.chemistry.tick)!=post_tick:raise RuntimeError('Language adaptive scope changed anchor')
        return dict(seed=seed,source_sha256=source,actual_old_training=pre['physical_ticks'],arms=result,restored=True)
    finally:restore(init,sha,clock)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--no-language',action='store_true');a=p.parse_args()
    if a.out.exists() or a.out.is_symlink():p.error('Unused report path')
    train=collect(TRAIN);dev=collect(DEV)
    if split_ids(train)&split_ids(dev):raise RuntimeError('TRAIN/DEV bank row overlap')
    rule,fixed,by_cell,cal=calibrate(train,dev)
    print('fit',fixed,cal['selected_ridge'],cal['selected_advantage'],cal['dev_fixed_correct_bits'],cal['dev_adaptive_correct_bits'],flush=True)
    test=collect(TEST)
    if (split_ids(train)|split_ids(dev))&split_ids(test):raise RuntimeError('Test bank row overlap')
    result=test_capacity(test,rule,fixed,by_cell)
    sums={k:_aggregate([r['arms'][k]['metrics'] for r in result]) for k in ('cue','nominal','fixed_global','fixed_cell_dev','adaptive')}
    print('test',[(k,v['bit_accuracy'],v['exact_pattern_recall'],v['unknown_false_admission_rate']) for k,v in sums.items()],flush=True)
    language=[] if a.no_language else [language_probe(seed,rule,fixed) for seed in (17,31,53)]
    with a.out.open('x') as out:json.dump(dict(status='ADAPTIVE_CA3_NATIVE_DIAGNOSTIC_NOT_ACCEPTED',source_sha256=runtime_source_sha256(),
        train_seeds=TRAIN,dev_seeds=DEV,test_seeds=TEST,train_fixtures=[r['receipt'] for r in train],dev_fixtures=[r['receipt'] for r in dev],
        fixed_global=fixed,fixed_cell_dev=[dict(cell=k,step=v) for k,v in by_cell.items()],rule=asdict(rule),calibration=cal,test=result,aggregate=sums,language=language,
        release_permitted=False,G3_tested=False),out,indent=2,allow_nan=False)
if __name__=='__main__':main()
