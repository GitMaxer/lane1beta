"""GOA geometry on real HAPT postural transitions, participant-disjoint.

Input only 64 frames BEFORE plus first 16 motion samples; target compares
independently observed end orientation, final 16 motion samples, and duration.
No target descriptor is read into the chart. These are observational targets,
not causally identified interventions, graph-search results, or native HKB calls.
Raw public participant data is not retained in the repository.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import time, zipfile
import numpy as np
from .geometry import EffectBatch, assert_independent_batches
from .benchmark import (_context, select_models, predict, rmse, timings, _full_predict)

HAPT_SHA = '4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09'
BEFORE={7:5,8:4,9:4,10:6,11:5,12:6}


def load(path: Path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=HAPT_SHA:
        raise ValueError('HAPT archive pin mismatch')
    events={}; cache={}; rejects={'too_short':0,'unobservable_context':0}
    with zipfile.ZipFile(path) as z:
        labels=np.loadtxt(z.open('RawData/labels.txt'),dtype=int)
        for ix,row in enumerate(labels):
            exp,user,activity,start,end=map(int,row)
            if activity not in BEFORE or (user,activity) in events or ix==0: continue
            prev=labels[ix-1]
            if prev[0]!=exp or prev[2]!=BEFORE[activity] or prev[4]!=start-1 or prev[4]-prev[3]+1<64:
                rejects['unobservable_context']+=1; continue
            if end-start+1<32:
                rejects['too_short']+=1; continue
            if exp not in cache:
                acc=np.loadtxt(z.open(f'RawData/acc_exp{exp:02d}_user{user:02d}.txt'))
                gyro=np.loadtxt(z.open(f'RawData/gyro_exp{exp:02d}_user{user:02d}.txt'))
                if acc.shape!=gyro.shape or acc.shape[1]!=3: raise ValueError('sensor pair shape mismatch')
                cache[exp]=np.concatenate((acc,gyro),axis=1)
            sig=cache[exp]
            if start<=64 or end+64>len(sig): continue
            before=sig[start-1-64:start-1]; early=sig[start-1:start-1+16]
            late=sig[end-16:end]; after=sig[end:end+64]
            if not all(np.isfinite(v).all() for v in (before,early,late,after)): raise ValueError('nonfinite sensor')
            if start+15 >= end-15: raise ValueError('early/late window overlap')
            a=before[:,:3].mean(axis=0); b=after[:,:3].mean(axis=0)
            a=a/max(np.linalg.norm(a),1e-12); b=b/max(np.linalg.norm(b),1e-12)
            # Three input blocks: before orientation, initial acceleration change,
            # initial gyro. Shared by all comparator arms.
            inp=np.concatenate((a,early[:,:3].mean(axis=0)-before[:,:3].mean(axis=0),early[:,3:].mean(axis=0)))
            targets=(b, (late/np.array([1.,1.,1.,2.,2.,2.])).ravel()/4., np.array([np.log1p(end-start+1)]))
            events[user,activity]=dict(source=f'exp{exp:02d}:user{user:02d}:samples{start}-{end}',x=inp,effects=targets)
    users=sorted({u for u,k in events if all((u,j) in events for j in BEFORE)})
    records=[(u,a,events[u,a]) for u in users for a in BEFORE]
    return records,rejects


def pairs(participants, ids, rng, limit):
    i,j=np.triu_indices(len(ids),1); a,b=ids[i],ids[j]; valid=participants[a]!=participants[b]
    a,b=a[valid],b[valid]
    r=rng.choice(len(a),min(limit,len(a)),replace=False)
    return a[r],b[r]


def frame_chart(x,fit_ids,dims,rng):
    # FIT-only centering/scale; bounded radial transform shared by all arms
    # prevents spherical chart aliases for held observations without clipping.
    output=[]; params=[]
    for block,d in zip(np.split(x,3,axis=-1),dims):
        center=np.mean(block[fit_ids],axis=0); z=block-center
        radius=np.linalg.norm(z,axis=-1,keepdims=True)
        scale=max(float(np.median(radius[fit_ids])),1e-8)
        z=np.divide(z,radius,out=np.zeros_like(z),where=radius>0)*np.tanh(radius/scale)
        rot=np.linalg.qr(rng.normal(size=(d,3)))[0].T
        output.append(z@rot)
        params.append((center,scale,rot))
    return np.concatenate(output,axis=-1),params


def _effects(targets,p):
    a,b=p
    return np.column_stack([np.sum((v[a]-v[b])**2,axis=-1) for v in targets])


def make_batches(records,seed,dims,limit=384):
    rng=np.random.default_rng(seed)
    participants=np.array([r[0] for r in records]); source=[r[2]['source'] for r in records]
    x=np.stack([r[2]['x'] for r in records]); targets=[np.stack([r[2]['effects'][i] for r in records]) for i in range(3)]
    users=np.unique(participants); u=rng.permutation(users)
    groups=(u[:12],u[12:19],u[19:])
    if not all(len(g)>2 for g in groups): raise ValueError('insufficient participant split')
    ids=[np.flatnonzero(np.isin(participants,g)) for g in groups]
    pr=[pairs(participants,z,rng,limit) for z in ids]
    scale=np.maximum(np.median(_effects(targets,pr[0]),axis=0),1e-8)
    x,params=frame_chart(x,ids[0],dims,rng)
    result=[]
    for role,p in zip(('fit','cal','held'),pr):
        a,b=p; n=len(a)
        obs=_effects(targets,p)/scale
        if role=='fit':
            # Each physical pair supplies three measured context outcomes; source
            # groups balance repeated components and participants' repeated pairs.
            c=np.tile(np.eye(3),(n,1)); a=np.repeat(a,3); b=np.repeat(b,3)
            obs=obs.ravel()
        else:
            c=_context(rng,n,role); obs=np.sum(obs*c,axis=1)
        sid=tuple(f'{source[i]}|{source[j]}|{k}' for k,(i,j) in enumerate(zip(a,b)))
        sg=tuple(f'HAPT:{min(participants[i],participants[j])}:{max(participants[i],participants[j])}' for i,j in zip(a,b))
        result.append(EffectBatch(x[a],x[b],c,obs,sid,sg,HAPT_SHA))
    assert_independent_batches(*result)
    return (*result,groups,sum(z.nbytes+r.nbytes+8 for z,s,r in params))


def run_panel(records,seed,dims):
    fit,cal,held,groups,chart_bytes=make_batches(records,seed,dims)
    t0=time.perf_counter(); flat,curved,full,selected=select_models(dims,fit,cal); fit_time=1000*(time.perf_counter()-t0)
    r=dict(seed=seed,dims=dims,participants=[g.tolist() for g in groups],fit_rows=len(fit.left),cal_rows=len(cal.left),held_rows=len(held.left),fit_groups=len(set(fit.source_groups)),cal_groups=len(set(cal.source_groups)),held_groups=len(set(held.source_groups)),cal_flat=flat[0],cal_curved=curved[0],best_curvature=curved[1],curvature_promoted=any(selected.chart.curvatures),fit_all_ms=fit_time,metric_numeric_nbytes=selected.numeric_nbytes,shared_projection_numeric_nbytes=chart_bytes,actual_hkb_calls=0)
    for label,metric in [('flat',flat[2]),('curved',curved[2]),('selected',selected)]:
        pred=predict(metric,held)
        r[label+'_held_rmse']=rmse(pred,held.effect_squared,held)
        r[label+'_held_latency_ms']=timings(lambda:predict(metric,held))
        a=np.sign(np.diff(pred)); b=np.sign(np.diff(held.effect_squared)); good=b!=0
        r[label+'_pair_order_fraction']=float(np.mean(a[good]==b[good]))
    if full is not None:
        r.update(full_held_rmse=rmse(_full_predict(full[2],held),held.effect_squared,held),full_cal=full[0],full_dense_numeric_nbytes=full[2].nbytes,full_held_latency_ms=timings(lambda:_full_predict(full[2],held)))
    return r


def run(path,seeds=(18701,18713,18719,18731,18743,18749),dims_list=((3,3,3),(24,24,16))):
    records,rejects=load(path)
    rows=[run_panel(records,seed,dims) for seed in seeds for dims in dims_list]
    summary={}
    for dims in dims_list:
        rr=[r for r in rows if r['dims']==dims]
        fields=('flat_held_rmse','curved_held_rmse','selected_held_rmse','full_held_rmse','flat_held_latency_ms','selected_held_latency_ms','full_held_latency_ms','flat_pair_order_fraction','selected_pair_order_fraction')
        summary[str(sum(dims))+'D']={f:float(np.mean([r[f] for r in rr])) for f in fields if all(f in r for r in rr)}
        summary[str(sum(dims))+'D'].update(panels=len(rr),curvature_promoted=sum(r['curvature_promoted'] for r in rr),same_metric_numeric_bytes=rr[0]['metric_numeric_nbytes'],shared_projection_numeric_bytes=rr[0]['shared_projection_numeric_nbytes'])
    return dict(scope='Detached real observational HAPT outcome similarity, no HKB/native generation, independent participants within each split and repeated participants across seeds.',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha256=HAPT_SHA,total_events=len(records),participants=len(set(r[0] for r in records)),rejected_candidate_events=rejects,rows=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--hapt',type=Path,required=True); p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO02_HAPT_RESULTS.json')); p.add_argument('--quick',action='store_true'); a=p.parse_args()
    r=run(a.hapt,seeds=(18701,) if a.quick else (18701,18713,18719,18731,18743,18749)); a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
