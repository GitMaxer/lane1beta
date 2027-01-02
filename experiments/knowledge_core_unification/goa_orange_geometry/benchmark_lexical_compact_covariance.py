"""GEO34 positive direct-pair lexical covariance under explicit retained budget."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import (WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical,make_inventory,verify_disjoint,rank_stats)
from .benchmark_lexical_phase_rotor import inventory_table,pairs
from .lexical_compact_covariance import (DIM,RANKS,RIDGES,BUDGETS,MODES,residual_covariance,fit_covariance,full_precision,score_prepared,dense_score)

SEEDS=(340901,340907,340913,340921,340927,340933)
FAMILIES=('diag','pca_cov','pca_corr','random','fa_em')
CONTROLS=('raw','diag','pca_cov','pca_corr','random')

def timing(fn,n=1):
    ms=[];result=None
    for _ in range(n):
        t=time.perf_counter();result=fn();ms.append((time.perf_counter()-t)*1e3)
    return float(np.median(ms)),result

def key(mode,rank,lam):return f'{mode}:{rank}:{lam}'

def model_digest(p):
    z=np.ascontiguousarray(p,dtype='<f8');return hashlib.sha256(z.tobytes()).hexdigest()

def compact_eval(model,x,q,c,inv,repeat=1,parity=False):
    prep_ms,z=timing(lambda:model.prepare(x),repeat)
    score_ms,s=timing(lambda:score_prepared(z,q,c),repeat)
    r=rank_stats(s,inv)
    rec=dict(ranks=r,prepare_ms=prep_ms,score_ms=score_ms,feature_cache_bytes=z[0].nbytes+z[1].nbytes,
       feature_bytes_per_entity=(z[0][0].nbytes+z[1][0].nbytes),entities=len(x))
    if parity:
        P=model.dense();e,U=np.linalg.eigh((P+P.T)*.5)
        if e.min()<=0:raise AssertionError('positive precision dense parity')
        tab=x@(U*np.sqrt(e)[None,:]);s0=dense_score(tab,q,c)
        err=float(np.max(abs(s-s0)));scale=max(float(np.max(abs(s0))),1.)
        if err>1e-9*scale:raise AssertionError('compact/dense metric mismatch')
        rec.update(dense_oracle_max_error=err,dense_oracle_relative_error=err/scale,dense_oracle_pairs=int(s.size),
            dense_oracle_mrr_difference=float(r['macro_mrr']-rank_stats(s0,inv)['macro_mrr']))
    return rec

def full_eval(p,x,q,c,inv,repeat=1):
    pm,tab=timing(lambda:x@p,repeat);sm,s=timing(lambda:dense_score(tab,q,c),repeat)
    return dict(ranks=rank_stats(s,inv),prepare_ms=pm,score_ms=sm,feature_cache_bytes=tab.nbytes,feature_bytes_per_entity=tab[0].nbytes,entities=len(tab))

def raw_eval(x,q,c,inv,repeat=1):
    sm,s=timing(lambda:dense_score(x,q,c,cosine=True),repeat)
    return dict(ranks=rank_stats(s,inv),prepare_ms=0.,score_ms=sm,feature_cache_bytes=x.nbytes,feature_bytes_per_entity=x[0].nbytes,entities=len(x))

def choose(candidates,records):
    return max(candidates,key=lambda k:(records[k]['cal']['ranks']['macro_mrr'],-records[k]['numeric_bytes'],-records[k]['lambda']))

def fit_all(fit,cal,known,features,seed):
    x,y,g=pairs(fit,known);C=residual_covariance(x,y,g);cx,cq,cc,ids=inventory_table(cal,features)
    records={};models={}
    records['raw']=dict(mode='raw',rank=0,lambda_=0.,numeric_bytes=0,cal=raw_eval(cx,cq,cc,cal))
    records['raw']['lambda']=0.;models['raw']=None
    # Positive direct residual covariance only; control and candidate fitting
    # never sees cal candidates (only scores them after model construction).
    for lam in RIDGES:
        k=key('full',DIM,lam);fit_ms,(p,stat)=timing(lambda:full_precision(C,lam))
        models[k]=p;records[k]=dict(mode='full',rank=DIM,lambda_=lam,numeric_bytes=p.nbytes,fit=stat,fit_ms=fit_ms,sha=model_digest(p),cal=full_eval(p,cx,cq,cc,cal));records[k]['lambda']=lam
        for rank in RANKS:
            modes=('diag',)if rank==0 else MODES[1:]
            for mode in modes:
                k=key(mode,rank,lam);fit_ms,(model,stat)=timing(lambda:fit_covariance(C,mode,rank,lam,seed))
                models[k]=model;records[k]=dict(mode=mode,rank=rank,lambda_=lam,numeric_bytes=model.nbytes,fit=stat,fit_ms=fit_ms,sha=model.digest,
                     cal=compact_eval(model,cx,cq,cc,cal));records[k]['lambda']=lam
    choices={}
    for budget in BUDGETS:
        family={}
        for mode in FAMILIES:
            ks=[k for k,v in records.items()if v['numeric_bytes']<=budget and (v['mode']==mode or (v['mode']=='diag'and mode!='diag'))]
            family[mode]=choose(ks,records)
        family['raw']='raw'
        family['full']=choose([k for k,v in records.items()if v['mode']=='full'],records)
        family['strongest']=choose([family[m]for m in CONTROLS],records)
        rank=records[family['fa_em']]['rank']
        if rank:
            matched=[k for k,v in records.items()if v['rank']==rank and v['mode']in ('pca_cov','pca_corr','random')]
        else:matched=[k for k,v in records.items()if v['mode']=='diag']
        family['rank_matched']=choose(matched,records)
        choices[str(budget)]=family
    return records,models,choices,model_digest(C)

def eval_held(held,features,records,models,choices):
    x,q,c,ids=inventory_table(held,features)
    used=sorted({k for fam in choices.values()for k in fam.values()})
    for k in used:
        v=records[k];model=models[k]
        if v['mode']=='raw':h=raw_eval(x,q,c,held,3)
        elif v['mode']=='full':h=full_eval(model,x,q,c,held,3)
        else:h=compact_eval(model,x,q,c,held,3,True)
        v['held']=h

def compare(records,a,b):
    out={}
    for sp in ('cal','held'):
        x=records[a][sp]['ranks'];y=records[b][sp]['ranks']
        gain=x['macro_mrr']-y['macro_mrr'];wins=sum(x['per_group'][g]['mrr']>y['per_group'][g]['mrr']for g in y['per_group'])
        out[sp]=dict(gain=gain,categories_improved=wins,pass_gate=bool(gain>=.01 and wins>=2))
    out['joint']=out['cal']['pass_gate']and out['held']['pass_gate']
    return out

def panel(fit,cal,held,known,features,seed):
    t=time.perf_counter();records,models,choices,Cdigest=fit_all(fit,cal,known,features,seed)
    eval_held(held,features,records,models,choices);gates={}
    for b,f in choices.items():
        a=f['fa_em'];r=records[a];converged=bool(r['rank']>0 and r['mode']=='fa_em'and r['fit']['converged'])
        strong=compare(records,a,f['strongest']);matched=compare(records,a,f['rank_matched'])
        raw=records['raw']['held']['ranks']['macro_mrr'];full=records[f['full']]['held']['ranks']['macro_mrr'];selected=r['held']['ranks']['macro_mrr']
        gates[b]=dict(converged=converged,rank=r['rank'],numeric_bytes=r['numeric_bytes'],strong=strong,matched=matched,
           full_gap=selected-full,raw_gain=selected-raw,full_psd_gain=full-raw,preserve_full=bool(selected>=full-.005 and selected>=raw+.005),joint=bool(converged and strong['joint']))
    return dict(seed=seed,relation=fit.relation,fit_groups=sorted(set(map(int,fit.groups))),cal_groups=sorted(set(map(int,cal.groups))),held_groups=sorted(set(map(int,held.groups))),
       fit_source_sha=fit.sha,cal_source_sha=cal.sha,held_source_sha=held.sha,covariance_sha=Cdigest,
       fit_count=len(fit.queries),cal_count=len(cal.queries),held_count=len(held.queries),fit_entities=len(fit.entity_ids),cal_entities=len(cal.entity_ids),held_entities=len(held.entity_ids),
       choices=choices,gates=gates,records=records,wall_seconds=time.perf_counter()-t)

def run(path,out,panel_index=None,resume=False):
    nodes,edges,names=load_archive(path);eligible=[(a,b,r)for a,b,r in edges if nodes[a].group==nodes[b].group and nodes[a].group in GROUPS];known=set(eligible)
    ids=sorted({x for a,b,r in eligible for x in (a,b)});t=time.perf_counter();features={i:lexical(nodes[i])for i in ids}
    print('source',len(nodes),len(edges),len(eligible),len(ids),'features seconds',time.perf_counter()-t,flush=True)
    panels=[]
    if resume:
        old=json.loads(out.read_text());panels=old['panels']
        if old['archive']!=WN_ARCHIVE or old['member']!=WN_NOUN:raise ValueError('source changed')
    keys={(p['seed'],p['relation'])for p in panels}
    for i,seed in enumerate(SEEDS):
        if panel_index is not None and i!=panel_index:continue
        order=np.random.default_rng(seed).permutation(GROUPS)
        for rel in RELATIONS:
            if (seed,rel)in keys:continue
            fit,cal,held=[make_inventory(nodes,eligible,features,gg,rel,seed,240)for gg in (order[:5],order[5:8],order[8:])]
            verify_disjoint(fit,cal,held);r=panel(fit,cal,held,known,features,seed);panels.append(r)
            obj=dict(archive=WN_ARCHIVE,member=WN_NOUN,nodes=len(nodes),direct_pointers=len(edges),eligible_pointers=len(eligible),feature_entities=len(ids),
                 names={str(g):names[g]for g in GROUPS},source='WordNet 3.0 Copyright 2006 Princeton University, NLTK corpus redistribution; dataset not copied',panels=panels)
            tmp=out.with_name(out.name+'.tmp');tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));tmp.replace(out)
            c=r['choices']['4096'];print(seed,rel,c['fa_em'],c['strongest'],c['full'],r['gates']['4096'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--wordnet',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args();run(args.wordnet,args.out,args.panel,args.resume)
