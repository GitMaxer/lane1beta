#!/usr/bin/env python3
"""R2 detached, exactly dose-matched continual shared readout over frozen R1 vectors."""
from __future__ import annotations
import argparse,gzip,hashlib,json,math,resource,time
from pathlib import Path
import numpy as np
from benchmark import VARIANTS,require,sha,asha,fsha,unit_rows,class_metrics

EPOCHS=2
GAIN=.1
CAP=.035
SPACES=('physical64','typed64')
TASKS=('relation_label','random_label')
ORDERS=('AB','BA')


def load_world(path):
    report=json.loads((path/'report.json').read_text());source_file=path/'source_rows.jsonl.gz';vec_file=path/'vectors_weights_predictions.npz'
    for p in (source_file,vec_file):require(sha(p.read_bytes())==report['files'][p.name]['sha256'],'source R1 file digest')
    with gzip.open(source_file,'rt',encoding='utf-8')as f:rows=[json.loads(l)['gold']for l in f]
    require(len(rows)==report['dataset']['rows'],'source count')
    a=np.load(vec_file,allow_pickle=False);features={}
    for space in SPACES:
        features[space]=[]
        for variant in VARIANTS:
            x=a[f'{variant}_{space}'];key='vector_sha'if space=='physical64'else'typed_sha'
            require(asha(x)==report['variants'][variant][key],'R1 vector exact bytes')
            features[space].append(unit_rows(x))
        features[space]=np.stack(features[space])
    return report,rows,features


def softmax(x):
    z=x-x.max(axis=-1,keepdims=True);e=np.exp(z);return e/e.sum(axis=-1,keepdims=True)


def grad(X,W,y):
    scores=np.einsum('md,mdc->mc',X,W);error=-softmax(scores);error[:,y]+=1.;return X[:,:,None]*error[:,None,:]


def predictions(X,W):return np.argmax(np.einsum('mnd,mdc->mnc',X,W),axis=2)


def summaries(rows,labels,P,phase_indices):
    result={}
    for m,variant in enumerate(VARIANTS):
        item={}
        for phase in ('A','B'):
            item[phase]={}
            for split in ('fit','held_seen','held_combo'):
                ix=phase_indices[phase][split];item[phase][split]=class_metrics(labels[ix],P[m,ix],4)
        result[variant]=item
    return result


def retention(before,after,labels,old,new,phase_indices):
    out={}
    for m,variant in enumerate(VARIANTS):
        item={}
        for split in ('fit','held_seen','held_combo'):
            prior=phase_indices[old][split];future=phase_indices[new][split];b=before[m,prior]==labels[prior];a=after[m,prior]==labels[prior];bb=before[m,future]==labels[future];aa=after[m,future]==labels[future]
            item[split]={'old_n':len(prior),'old_prior_correct':int(b.sum()),'old_after_correct':int(a.sum()),'old_retained_same':int(np.sum(a&b)),'old_lost':int(np.sum(b&~a)),'old_newly_correct':int(np.sum(~b&a)),'new_n':len(future),'new_prior_correct':int(bb.sum()),'new_after_correct':int(aa.sum()),'new_gain':int(aa.sum()-bb.sum()),'new_newly_correct':int(np.sum(aa&~bb)),'new_prior_lost':int(np.sum(bb&~aa))}
        out[variant]=item
    return out


def conflict_probe(rows,X,W,labels,old,new):
    # Match train-only source by identity/context, choose smallest role and fixed raw source view.
    a={};b={}
    for i,r in enumerate(rows):
        if r['split']!='fit':continue
        key=(r['identity'],r['context']);phase='A'if r['role']<2 else'B';d=a if phase==old else b
        if key not in d:d[key]=i
    pairs=[(a[k],b[k])for k in sorted(a.keys()&b.keys())];require(len(pairs)>0,'paired train conflict inventory')
    cos=[]
    for i,j in pairs:
        ga=grad(X[:,i,:],W,int(labels[i])).reshape(len(VARIANTS),-1);gb=grad(X[:,j,:],W,int(labels[j])).reshape(len(VARIANTS),-1);den=np.linalg.norm(ga,axis=1)*np.linalg.norm(gb,axis=1)
        cos.append(np.divide(np.sum(ga*gb,axis=1),den,out=np.zeros_like(den),where=den>1e-12))
    C=np.stack(cos)
    return {variant:{'pairs':len(C),'negative_cosine':int(np.sum(C[:,m]<-1e-9)),'median_cosine':float(np.median(C[:,m])),'mean_cosine':float(np.mean(C[:,m]))}for m,variant in enumerate(VARIANTS)}


def run_one(report,rows,X,seed,space,task,order):
    M=len(VARIANTS);N=len(rows);D=64;C=4
    require(X.shape==(M,N,D),'R2 exact geometry inventory')
    phase_idx={phase:{split:np.array([i for i,r in enumerate(rows)if r['split']==split and ('A'if r['role']<2 else'B')==phase],dtype=np.int32)for split in ('fit','held_seen','held_combo')}for phase in ('A','B')}
    for phase in ('A','B'):require(len(phase_idx[phase]['fit'])==384,'exact phase fit source count')
    labels=np.array([r[task]for r in rows],dtype=np.int32)
    # Same deterministic init and per-phase schedule in both directions/spaces/tasks.
    rng=np.random.default_rng(np.random.SeedSequence([seed,801871]));w0=rng.normal(0,.01,size=(D,C));W=np.repeat(w0[None,:,:],M,axis=0)
    schedule={}
    for k,phase in enumerate(('A','B')):
        rr=np.random.default_rng(np.random.SeedSequence([seed,12819,k]));schedule[phase]=np.concatenate([rr.permutation(phase_idx[phase]['fit'])for _ in range(EPOCHS)])
    old,new=order;steps=len(schedule[old])+len(schedule[new]);source_idx=np.empty(steps,np.int32);teacher=np.empty(steps,np.int8);raw=np.empty((steps,M),np.float64);actual=np.empty((steps,M),np.float64);dose=np.empty(steps,np.float64);hashes=np.empty((steps,M),dtype='S64');phase_names=np.empty(steps,dtype='S1')
    endpoints={'initial_W':W.copy()};preds={'initial':predictions(X,W)};step=0;conflict=None
    for phase in order:
        for i in schedule[phase]:
            require(rows[int(i)]['split']=='fit','no held source update')
            g=grad(X[:,i,:],W,int(labels[i]));d=GAIN*g;norm=np.linalg.norm(d.reshape(M,-1),axis=1);common=min(CAP,float(norm.min()));scale=np.divide(common,norm,out=np.zeros_like(norm),where=norm>1e-14);delta=d*scale[:,None,None]
            before=W.copy();W+=delta;actual_step=np.linalg.norm((W-before).reshape(M,-1),axis=1)
            require(np.max(np.abs(actual_step-common))<=1e-10 and np.max(actual_step-norm)<=1e-10,'actual local dose match and no raw amplification')
            source_idx[step]=i;teacher[step]=labels[i];raw[step]=norm;actual[step]=actual_step;dose[step]=common;phase_names[step]=phase.encode();hashes[step]=[fsha(w).encode()for w in W];step+=1
        endpoints[f'after_{phase}_W']=W.copy();preds[f'after_{phase}']=predictions(X,W)
        if phase==old:conflict=conflict_probe(rows,X,W,labels,old,new)
    require(step==steps,'complete identical source schedule')
    out={'scope':'DETACHED synthetic linear readout; no native writer/tick/generation','seed':seed,'family':report['family'],'space':space,'task':task,'order':order,'feature_input_sha':asha(X),'readout_parameters_per_arm':D*C,'initial_W_sha':fsha(w0),'bridge_parameters':report['parameter_budget']['actual_bridge_params'],'epochs_per_phase':EPOCHS,'updates_per_arm':steps,'lessons_per_phase':len(schedule[old]),'gain':GAIN,'common_cap':CAP,'dose':{'sum_common':float(dose.sum()),'sum_actual_by_arm':dict(zip(VARIANTS,actual.sum(axis=0).tolist())),'max_actual_match_error':float(np.max(np.abs(actual-dose[:,None]))),'max_actual_over_raw':float(np.max(actual-raw)),'under_cap_rows':int(np.sum(dose<CAP-1e-12)),'zero_rows':int(np.sum(dose==0))},'endpoints':{k:summaries(rows,labels,P,phase_idx)for k,P in preds.items()},'retention':retention(preds[f'after_{old}'],preds[f'after_{new}'],labels,old,new,phase_idx),'same_identity_context_train_gradient_conflict_at_switch':conflict,'terminal_W_sha_by_arm':dict(zip(VARIANTS,[fsha(w)for w in W]))}
    arrays={'source_index':source_idx,'teacher_label':teacher,'raw_proposed_norm':raw,'actual_applied_norm':actual,'common_dose':dose,'phase':phase_names,'W_hash_each_step':hashes,**endpoints,**{f'pred_{k}':v.astype(np.int8)for k,v in preds.items()}}
    return out,arrays


def main():
    p=argparse.ArgumentParser();p.add_argument('--r1',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--spaces',nargs='+',choices=SPACES,default=list(SPACES));p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS));a=p.parse_args();require(not a.out.exists(),'unique result root');a.out.mkdir(parents=True)
    index=[]
    for root in a.r1:
        for rec in json.loads((root/'index.json').read_text())['worlds']:
            path=(root/rec['report']).parent;require(sha((path/'report.json').read_bytes())==rec['report_sha'],'R1 report exact pin');report,rows,X=load_world(path);d=a.out/f"{report['seed']}-{report['family']}";d.mkdir();t0=time.perf_counter();summaries=[]
            for space in a.spaces:
                for task in a.tasks:
                    for order in ORDERS:
                        result,arrays=run_one(report,rows,X[space],report['seed'],space,task,order);stem=f'{space}-{task}-{order}';np.savez_compressed(d/f'{stem}.npz',**arrays);result['receipt_file_sha']=sha((d/f'{stem}.npz').read_bytes());(d/f'{stem}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');summaries.append({'path':f'{stem}.json','sha':sha((d/f'{stem}.json').read_bytes())})
            meta={'seed':report['seed'],'family':report['family'],'source_report_sha':rec['report_sha'],'candidate_sha':report['candidate_source_sha'],'world_wall_s':time.perf_counter()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'results':summaries};(d/'index.json').write_text(json.dumps(meta,indent=2)+'\n');index.append({'path':str(d.relative_to(a.out)/'index.json'),'sha':sha((d/'index.json').read_bytes())});print(meta['seed'],meta['family'],round(meta['world_wall_s'],2),flush=True)
    (a.out/'index.json').write_text(json.dumps({'scope':'DETACHED synthetic','worlds':index},indent=2)+'\n')
if __name__=='__main__':main()
