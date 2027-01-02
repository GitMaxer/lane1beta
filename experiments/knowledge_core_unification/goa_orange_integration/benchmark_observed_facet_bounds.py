"""G49 pinned external numeric audit; no natural missingness or HKB claims."""
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse,json
import numpy as np
from .benchmark_mhealth_context import load,SOURCE_SHA
from .observed_facet_bounds import facet_bounds

def simplex(x,mean,std):
    xx=((x-mean)/std).reshape(-1,9,2)
    logits=np.concatenate((np.clip(xx,-10,10),np.zeros((*xx.shape[:2],1))),axis=-1)
    exp=np.exp(logits-logits.max(-1,keepdims=True));return exp/exp.sum(-1,keepdims=True)

def evaluate(q,x,qmask,mask,refine=False):
    qq=q.copy();xx=x.copy();qq[qmask]=np.nan;xx[mask]=np.nan
    now=perf_counter();lo,hi,shared=facet_bounds(qq,xx);elapsed=(perf_counter()-now)*1000
    d=np.sum((q-x)**2,axis=(1,2)); winner=np.argmin(d)
    common=~(mask|qmask[None,:]);known=np.where(common,np.sum((q-x)**2,axis=-1),0).sum(-1)
    broad_hi=known+2*(len(q)-shared)+1e-8*len(q);broad_lo=np.maximum(0.,known-1e-8*len(q))
    possible=np.flatnonzero(lo<=hi.min());broad=np.flatnonzero(broad_lo<=broad_hi.min())
    a=qq.copy();b=xx.copy();a[qmask]=1/3;b[mask]=1/3
    normalized=np.divide(known,shared,out=np.full_like(known,np.inf),where=shared>0.)
    complete=bool(common.all())
    out=dict(n=len(x),covered=int(np.sum((lo<=d)&(d<=hi))),contains=int(winner in possible),singleton=int(len(possible)==1),correct=int(len(possible)==1 and possible[0]==winner),set_size=len(possible),loose_singleton=int(len(broad)==1),loose_correct=int(len(broad)==1 and broad[0]==winner),loose_set_size=len(broad),complete=int(complete),complete_correct=int(complete),normalized_correct=int(np.argmin(normalized)==winner)if np.isfinite(normalized).any()else 0,centroid_correct=int(np.argmin(np.sum((a-b)**2,axis=(1,2)))==winner),ms=elapsed,known_bytes=int((~mask).sum()*24+(~qmask).sum()*24))

    if refine:
        from .shared_query_bounds import refine_possible
        start=perf_counter();r=refine_possible(qq,xx,tuple(map(int,possible)));extra=(perf_counter()-start)*1000
        out.update(refined_contains=int(winner in r.possible),refined_singleton=int(len(r.possible)==1),refined_correct=int(len(r.possible)==1 and r.possible[0]==winner),refined_size=len(r.possible),pairwise_comparisons=r.comparisons,extra_ms=extra)
    return out

def run(records,refine=False,new_seeds=False):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);rows=[]
    seeds=(22103,22109,22123,22129,22133,22147,22153,22159)if new_seeds else (5413,5431,5449,5471,5501,5507,5521,5557)
    for seed,omitted in zip(seeds,(1,3,4,6,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8))
        for phase,people in [('CAL',p[5:7]),('HELD',p[7:])]:
            for person in people:
                ids=np.flatnonzero((actor==person)&((activity!=omitted)if phase=='CAL'else True))
                rng=np.random.default_rng(seed+int(person)*101)
                for trial in range(48):
                    qid,*cid=rng.choice(ids,13,replace=False);q=z[qid];x=z[cid]
                    for mode in ('random10','random25','random50','device-block'):
                        r=np.random.default_rng(seed+int(person)*10007+trial*101+len(mode)*7+sum(map(ord,mode)))
                        if mode.startswith('random'):mask=r.random((12,9))<float(mode[-2:])/100
                        else:
                            mask=np.zeros((12,9),bool)
                            for i,k in enumerate(r.integers(0,3,size=12)):mask[i,k*3:(k+1)*3]=True
                        for qmode in ('complete','random10'):
                            qmask=np.zeros(9,bool)if qmode=='complete'else r.random(9)<.1
                            rows.append(dict(seed=seed,phase=phase,person=int(person),trial=trial,omitted=omitted,unseen_activity=bool(activity[qid]==omitted),mode=mode,qmode=qmode,**evaluate(q,x,qmask,mask,refine)))
    summary={}
    for phase in ('CAL','HELD'):
        for mode in ('random10','random25','random50','device-block'):
            for qmode in ('complete','random10'):
                group=[r for r in rows if r['phase']==phase and r['mode']==mode and r['qmode']==qmode]
                summary[f'{phase}/{mode}/{qmode}']=dict(queries=len(group),**{k:sum(r[k]for r in group)for k in ('n','covered','contains','singleton','correct','loose_singleton','loose_correct','complete','normalized_correct','centroid_correct')},mean_set_size=float(np.mean([r['set_size']for r in group])),mean_loose_set_size=float(np.mean([r['loose_set_size']for r in group])),median_ms=median(r['ms']for r in group),mean_known_bytes=float(np.mean([r['known_bytes']for r in group])))
                if refine:
                    summary[f'{phase}/{mode}/{qmode}'].update({k:sum(r[k]for r in group)for k in ('refined_contains','refined_singleton','refined_correct','pairwise_comparisons')})
                    summary[f'{phase}/{mode}/{qmode}'].update(mean_refined_size=float(np.mean([r['refined_size']for r in group])),median_extra_ms=median(r['extra_ms']for r in group),mean_extra_ms=float(np.mean([r['extra_ms']for r in group])))
    return dict(source='https://doi.org/10.24432/C5TW22',source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Real accelerometer descriptors, simulated missingness; fixed FIT standardization, synthetic masks on CAL and actor-disjoint HELD, repeated actor folds. Full descriptor distance is the geometric oracle, not action/semantic truth. Times numerical kernel only, not HKB. No learned selector or source assertions.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--refine',action='store_true');p.add_argument('--new-seeds',action='store_true');a=p.parse_args();print(json.dumps(run(load(a.mhealth),a.refine,a.new_seeds),indent=2))
