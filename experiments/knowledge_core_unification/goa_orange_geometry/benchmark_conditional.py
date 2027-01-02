"""GEO06 context-conditioned curvature on unchanged source coordinates.

Pure source-disjoint FIT/CAL choose local or common curvature signatures;
second independent mixed CAL compares complete conditional/global/Euclidean
models, HELD all-anchor mixtures never used for fit/selection. Equal numerical
bytes for conditional, global chart + extra Euclidean terms, and finer split
Euclidean PSD. Supplemental full PSD at 6D or 9D is higher capacity.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .geometry import EffectBatch,ProductChart,assert_independent_batches
from .learned_orientation import _batch_digest
from .conditional_curvature import ConditionalCurvatureMetric,GlobalHybridMetric,SplitEuclideanMetric,_fit_row,_validate_fit
from .benchmark import _reference_dist,_context,rmse,timings,_fit_full,_full_predict
from .benchmark_hapt import load,pairs,frame_chart,_effects,HAPT_SHA

SIGNATURES=((0.,0.,0.),(-1.,0.,0.),(1.,0.,0.),(-.25,0.,0.),(.25,0.,0.),(-1.44,0.,0.),(1.44,0.,0.),(-1.,.5,0.),(1.,-.5,0.),(0.,1.,0.))
RIDGES=np.logspace(-5,2,len(SIGNATURES))
TRUE_SIG=((-1.,0.,0.),(1.,0.,0.),(0.,0.,0.))
TRUE_WEIGHTS=np.array([[1.7,.15,.25],[1.6,.25,.2],[1.5,.2,.3]])
VERSION='conditional-world-v1'


def predict(model,batch):return model.squared_distance(batch.left,batch.right,batch.context,source_version=batch.source_version)
def score(model,batch):return rmse(predict(model,batch),batch.effect_squared,batch)


def _points(rng,n):
    depth=rng.integers(1,7,n);bits=rng.integers(0,2,(n,6)); codes=(bits*2.**(-np.arange(1,7))).sum(axis=1)
    code=(np.floor(codes*2.**depth)+.5)/2.**depth;angle=2*np.pi*code
    # Common geometry gives both tree-call and angle-call same coordinates.
    tree=.20*depth[:,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    cont=rng.uniform(-.7,.7,(n,2)); position=rng.uniform(-.9,.9,(n,2))
    return (tree,cont,position),depth,bits,angle


def world_batch(seed,split,world,dims,rotations,n,*,prefix=None):
    rng=np.random.default_rng(seed);x,dx,bx,ax=_points(rng,n);y,dy,by,ay=_points(rng,n)
    if split in ('fit','cal-pure'): c=np.eye(3)[rng.integers(0,3,n)]
    else: c=_context(rng,n,'cal' if split=='cal-mixed' else 'held')
    actual=[]
    for a in range(3):
        if world=='analytic-conflict':
            v=np.column_stack([_reference_dist(l,r,k) for l,r,k in zip(x,y,TRUE_SIG[a])])
        else:
            v=np.column_stack([np.sum((l-r)**2,axis=-1) for l,r in zip(x,y)])
            if world=='topology-conflict' and a==0:
                common=np.minimum(np.cumprod(bx==by,axis=1).sum(axis=1),np.minimum(dx,dy))
                v[:,0]=(.2*(dx+dy-2*common))**2
            elif world=='topology-conflict' and a==1:
                v[:,0]=(.6*np.abs((ax-ay+np.pi)%(2*np.pi)-np.pi))**2
            elif world not in ('flat','topology-conflict'): raise ValueError(world)
        actual.append(np.sum(v*TRUE_WEIGHTS[a],axis=-1))
    target=np.sum(c*np.stack(actual,axis=1),axis=-1)
    target=np.maximum(0,target+rng.normal(0,.02,size=n)*max(np.mean(target),.1))
    # Same immutable source coordinates across all context and comparator arms.
    def embed(blocks):return np.concatenate([a@r+rng.normal(0,.008/np.sqrt(d),size=(n,d)) for a,d,r in zip(blocks,dims,rotations)],axis=1)
    left,right=embed(x),embed(y);prefix=prefix or f'{world}:{seed}:{split}'
    return EffectBatch(left,right,c,target,tuple(f'{prefix}:e:{i}' for i in range(n)),tuple(f'{prefix}:g:{i//4}' for i in range(n)),VERSION)


def fit_models(dims,fit,pure,mixed):
    assert_independent_batches(fit,pure,mixed);_validate_fit(fit);_validate_fit(pure)
    if len({fit.source_version,pure.source_version,mixed.source_version})!=1:raise ValueError('curvature calibration source versions differ')
    k=fit.context.shape[1];local=[[] for _ in range(k)];globals_=[];eucl=[];full=[];refused_local=0;refused_global=0
    t0=time.perf_counter()
    for sig in SIGNATURES:
        chart=ProductChart(tuple(dims),sig)
        for a in range(k):
            fm=fit.context[:,a]==1;cm=pure.context[:,a]==1
            try:
                f=chart.squared_components(fit.left[fm],fit.right[fm]);w=_fit_row(f,fit,fm,.001,1e-5)
                pred=chart.squared_components(pure.left[cm],pure.right[cm])@w
                error=float(np.sqrt(np.average((pred-pure.effect_squared[cm])**2,weights=pure.group_weights()[cm])))
                local[a].append((error,sig,w))
            except (ValueError,RuntimeError):refused_local+=1
    selected=[];choices=[]
    for rows in local:
        flat=next((row for row in rows if not any(row[1])),None)
        if flat is None:raise ValueError('anchor lacks identifiable flat control')
        best=min(rows,key=lambda x:x[0])
        # Extra nonzero factors must earn their own benefit; among candidates
        # within 2% of best, prefer fewer curved factors rather than adding
        # arbitrary second curvature because a first factor helps strongly.
        eligible=[row for row in rows if row[0]<=best[0]/.98]
        pick=min(eligible,key=lambda x:(sum(k!=0 for k in x[1]),x[0]))
        if best[0]>=.98*flat[0]:pick=flat
        selected.append(pick);choices.append(dict(flat_error=flat[0],best_error=best[0],best_signature=best[1],chosen_error=pick[0],signature=pick[1]))
    cond=ConditionalCurvatureMetric(tuple(ProductChart(tuple(dims),x[1]) for x in selected),np.stack([x[2] for x in selected]),fit.source_version,fit.evidence_ids,_batch_digest(fit))
    cond_ms=1000*(time.perf_counter()-t0);t0=time.perf_counter()
    for sig in SIGNATURES:
        chart=ProductChart(tuple(dims),sig)
        try:
            model=GlobalHybridMetric.fit(chart,fit);globals_.append((score(model,pure),sig,model))
        except (ValueError,RuntimeError):refused_global+=1
    if not globals_:raise ValueError('no supported global chart control')
    global_best=min(globals_,key=lambda x:x[0]);glob=min((x for x in globals_ if x[0]<=global_best[0]/.98),key=lambda x:(sum(k!=0 for k in x[1]),x[0]));global_ms=1000*(time.perf_counter()-t0);t0=time.perf_counter()
    for ridge in RIDGES:
        model=SplitEuclideanMetric.fit(tuple(dims),fit,ridge=float(ridge));eucl.append((score(model,pure),float(ridge),model))
    euclid=min(eucl,key=lambda x:x[0]);euclidean_ms=1000*(time.perf_counter()-t0)
    if sum(dims)<=12:
        for ridge in RIDGES:
            model=_fit_full(fit,float(ridge));full.append((rmse(_full_predict(model,pure),pure.effect_squared,pure),float(ridge),model))
    fullbest=min(full,key=lambda x:x[0]) if full else None
    models={'conditional':cond,'global_hybrid':glob[2],'split_euclidean':euclid[2]}
    if len({m.numeric_nbytes for m in models.values()})!=1:raise AssertionError('unequal numeric memory budgets')
    # second calibration split is independently sourced and unseen mixtures;
    # if conditional chart mixture refuses, it cannot be promoted.
    mixed_scores={};mixed_refusals=[]
    for name,m in models.items():
        try:mixed_scores[name]=score(m,mixed)
        except ValueError:mixed_scores[name]=None;mixed_refusals.append(name)
    bases=[k for k in ('global_hybrid','split_euclidean') if mixed_scores[k] is not None]
    if not bases:raise RuntimeError('no baseline supports mixed CAL')
    base=min(bases,key=lambda k:mixed_scores[k]); selected='conditional' if mixed_scores['conditional'] is not None and mixed_scores['conditional']<.98*mixed_scores[base] else base
    info=dict(local_choices=choices,global_signature=glob[1],global_pure_cal=glob[0],euclidean_pure_cal=euclid[0],euclidean_ridge=euclid[1],local_refused_candidates=refused_local,global_refused_candidates=refused_global,mixed_scores=mixed_scores,mixed_refusals=mixed_refusals,selected=selected,fit_ms=dict(conditional=cond_ms,global_hybrid=global_ms,split_euclidean=euclidean_ms))
    return models,fullbest,info


def _domain_stress(model):
    if not isinstance(model,ConditionalCurvatureMetric):return None
    # Determine a selected positive chart, then test a coordinate exactly
    # outside its conservative hemisphere. Other anchors' domains are unchanged.
    positive=[(a,j,k) for a,chart in enumerate(model.charts) for j,k in enumerate(chart.curvatures) if k>0]
    if not positive:return None
    a,j,k=positive[0];offset=sum(model.dims[:j]);x=np.zeros(sum(model.dims));y=x.copy();x[offset]=1.01*np.pi/(2*np.sqrt(k))
    K=len(model.charts);inside=x.copy();inside[offset]=.99*np.pi/(2*np.sqrt(k))
    choices={f'pure_{i}':np.eye(K)[i] for i in range(K)}
    excluding=np.ones(K);excluding[a]=0;excluding/=excluding.sum();choices['mixture_excluding_positive']=excluding
    tiny=excluding*(1-1e-9);tiny[a]=1e-9;choices['mixture_tiny_positive']=tiny
    choices['mixture_all']=np.ones(K)/K
    outcomes={}
    for label,c in choices.items():
        try:model.squared_distance(x,y,c,source_version=model.source_version);ok=True
        except ValueError:ok=False
        outcomes[label]=ok
    inside_ok=True
    try:model.squared_distance(inside,y,np.eye(K)[a],source_version=model.source_version)
    except ValueError:inside_ok=False
    return dict(positive_anchor=a,positive_factor=j,curvature=k,near_boundary_inside_pure_accepted=inside_ok,outside_context_accepted=outcomes)


def measure(dims,fit,pure,mixed,held):
    assert_independent_batches(fit,pure,mixed,held)
    if len({fit.source_version,pure.source_version,mixed.source_version,held.source_version})!=1:raise ValueError('held curvature source version differs')
    models,full,info=fit_models(dims,fit,pure,mixed)
    r=dict(fit_rows=len(fit.left),pure_cal_rows=len(pure.left),mixed_cal_rows=len(mixed.left),held_rows=len(held.left),fit_groups=len(set(fit.source_groups)),pure_cal_groups=len(set(pure.source_groups)),mixed_cal_groups=len(set(mixed.source_groups)),held_groups=len(set(held.source_groups)),numeric_nbytes=models['conditional'].numeric_nbytes,actual_hkb_calls=0,**info)
    # Record refusal coverage explicitly; no silent projection or exclusion.
    predictions={};masks={}
    for name,model in models.items():
        try:
            pred=predict(model,held);mask=np.ones(len(pred),dtype=bool)
        except ValueError:
            pred=np.zeros(len(held.left));mask=np.zeros(len(pred),dtype=bool)
            for i in range(len(pred)):
                try:pred[i]=model.squared_distance(held.left[i],held.right[i],held.context[i],source_version=held.source_version);mask[i]=True
                except ValueError:pass
        error=float(np.sqrt(np.average((pred[mask]-held.effect_squared[mask])**2,weights=held.group_weights()[mask]))) if np.any(mask) else None
        predictions[name]=pred;masks[name]=mask
        r[name]=dict(held_rmse=error,held_accepted=int(mask.sum()),held_total=len(mask),held_latency_ms=timings(lambda:predict(model,held)) if np.all(mask) else None)
    common=np.logical_and.reduce(tuple(masks.values()));r['common_held_accepted']=int(common.sum());r['common_held_total']=len(common)
    for name,pred in predictions.items():
        r[name]['common_support_rmse']=float(np.sqrt(np.average((pred[common]-held.effect_squared[common])**2,weights=held.group_weights()[common]))) if np.any(common) else None
    r['selected_held_rmse']=r[r['selected']]['held_rmse'];r['domain_stress']=_domain_stress(models['conditional'])
    if full is not None:r['full_psd']=dict(pure_cal_rmse=full[0],held_rmse=rmse(_full_predict(full[2],held),held.effect_squared,held),numeric_nbytes=full[2].nbytes,held_latency_ms=timings(lambda:_full_predict(full[2],held)))
    return r


def run_panel(seed,world,dims,n=720):
    rng=np.random.default_rng(seed);rotations=tuple(np.linalg.qr(rng.normal(size=(d,2)))[0].T for d in dims)
    fit=world_batch(seed+1,'fit',world,dims,rotations,n)
    pure=world_batch(seed+2,'cal-pure',world,dims,rotations,n//2)
    mixed=world_batch(seed+3,'cal-mixed',world,dims,rotations,n//2)
    held=world_batch(seed+4,'held',world,dims,rotations,n//2)
    r=measure(dims,fit,pure,mixed,held);r.update(seed=seed,world=world,dims=dims);return r


def make_real_batches(records,seed,dims,limit=384):
    rng=np.random.default_rng(seed);participants=np.array([r[0] for r in records]);source=[r[2]['source'] for r in records]
    x=np.stack([r[2]['x'] for r in records]);targets=[np.stack([r[2]['effects'][i] for r in records]) for i in range(3)]
    users=rng.permutation(np.unique(participants));groups=(users[:11],users[11:17],users[17:22],users[22:])
    if min(map(len,groups))<4:raise ValueError('insufficient disjoint participants')
    ids=[np.flatnonzero(np.isin(participants,g)) for g in groups];pr=[pairs(participants,z,rng,limit) for z in ids]
    scale=np.maximum(np.median(_effects(targets,pr[0]),axis=0),1e-8);x,params=frame_chart(x,ids[0],dims,rng)
    out=[]
    for role,p in zip(('fit','cal-pure','cal-mixed','held'),pr):
        a,b=p;n=len(a);obs=_effects(targets,p)/scale
        if role in ('fit','cal-pure'):
            c=np.tile(np.eye(3),(n,1));a=np.repeat(a,3);b=np.repeat(b,3);obs=obs.ravel()
        else:c=_context(rng,n,'cal' if role=='cal-mixed' else 'held');obs=np.sum(c*obs,axis=1)
        ids=tuple(f'{source[i]}|{source[j]}|{k}' for k,(i,j) in enumerate(zip(a,b)))
        sg=tuple(f'HAPT:{min(participants[i],participants[j])}:{max(participants[i],participants[j])}' for i,j in zip(a,b))
        out.append(EffectBatch(x[a],x[b],c,obs,ids,sg,HAPT_SHA))
    assert_independent_batches(*out)
    return (*out,groups,sum(z.nbytes+r.nbytes+8 for z,s,r in params))


def run_real(path,seeds,dims_list=((3,3,3),(24,24,16))):
    records,rejects=load(path);rows=[]
    for seed in seeds:
        for dims in dims_list:
            fit,pure,mixed,held,groups,payload=make_real_batches(records,seed,dims)
            r=measure(dims,fit,pure,mixed,held);r.update(seed=seed,world='HAPT',dims=dims,participants=[g.tolist() for g in groups],shared_projection_numeric_nbytes=payload);rows.append(r)
    return rows,dict(source='https://doi.org/10.24432/C54G7M',archive_sha256=HAPT_SHA,participants=len(set(r[0] for r in records)),events=len(records),rejected=rejects,observational=True)


def aggregate(rows):
    out={}
    for world,dims in sorted({(x['world'],tuple(x['dims'])) for x in rows}):
        rr=[r for r in rows if r['world']==world and tuple(r['dims'])==dims]
        def mean_or_none(values):
            v=[x for x in values if x is not None];return float(np.mean(v)) if v else None
        summary=dict(panels=len(rr),same_budget_numeric_bytes=rr[0]['numeric_nbytes'],selected_counts={k:sum(r['selected']==k for r in rr) for k in ('conditional','global_hybrid','split_euclidean')},selected_mean_held_rmse=mean_or_none([r['selected_held_rmse'] for r in rr]),domain_stress_panels=sum(r['domain_stress'] is not None for r in rr),conditional_held_wins_common_support=sum(r['conditional']['common_support_rmse'] is not None and r['conditional']['common_support_rmse']<min(r['global_hybrid']['common_support_rmse'],r['split_euclidean']['common_support_rmse']) for r in rr if r['global_hybrid']['common_support_rmse'] is not None and r['split_euclidean']['common_support_rmse'] is not None),common_held_accepted=sum(r['common_held_accepted'] for r in rr),common_held_total=sum(r['common_held_total'] for r in rr))
        for k in ('conditional','global_hybrid','split_euclidean','full_psd'):
            if k not in rr[0]:continue
            v=[r[k] for r in rr];summary[k]=dict(mean_held_rmse=mean_or_none([z['held_rmse'] for z in v]),mean_held_latency_ms=mean_or_none([z['held_latency_ms'] for z in v]))
            if 'held_total' in v[0]:summary[k].update(held_accepted=sum(z['held_accepted'] for z in v),held_total=sum(z['held_total'] for z in v),mean_common_support_rmse=mean_or_none([z['common_support_rmse'] for z in v]))
        out[f'{world}/{sum(dims)}D']=summary
    return out


def run(seeds=(30301,30307,30313,30319,30323,30341),worlds=('analytic-conflict','topology-conflict','flat'),dims_list=((2,2,2),(24,24,16)),n=720,hapt=None):
    rows=[run_panel(seed,world,dims,n) for seed in seeds for world in worlds for dims in dims_list];realmeta=None
    if hapt:
        real,realmeta=run_real(hapt,(18701,18713,18719,18731,18743,18749)[:len(seeds)]);rows.extend(real)
    return dict(scope='Detached context-conditioned curvature, synthetic intervention worlds and optional measured HAPT observation; no native, HKB read, source authority or causal claim for HAPT.',memory='Conditional, global hybrid, split Euclidean same 176-byte numerical payload at 3 anchors/3 factors. Full PSD is larger diagnostic. Same source coordinate arrays and FIT/CAL evidence, ten fits per anchor/arm.',hapt=realmeta,rows=rows,summary=aggregate(rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO06_CONDITIONAL_RESULTS.json'));p.add_argument('--hapt',type=Path);p.add_argument('--quick',action='store_true'); a=p.parse_args()
    r=run(seeds=(30301,) if a.quick else (30301,30307,30313,30319,30323,30341),n=360 if a.quick else 720,hapt=a.hapt);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
