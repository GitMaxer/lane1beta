"""GEO09 independent ordered/multiscale trajectory evaluation.

Actual HAPT actor-held missing-action retrieval (same G15 splits) and observed
future outcome prediction from fixed early motion only. Optional actual WISDM
phone/watch actor-held transfer, with same invariant channels for every arm.
All equal-budget families share feature width, FIT/CAL/HELD actors, 6 candidate
methods, reader/ridge search; raw PCA/random projection payload explicitly
separate. No HKB/native graph operations or causal claims from sensor labels.
"""
from __future__ import annotations
import argparse,hashlib,json,time,zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from ..orange_morphogenesis.hapt_observed_transitions import load as load_hapt,PHRASES as HAPT_PHRASES,HAPT_SHA
from ..orange_morphogenesis.wisdm_sensor_geometry import parse,aligned_windows,PHRASES as WISDM_PHRASES,WISDM_SHA,DT
from .trajectory_geometry import (ObservedTrajectory,TrajectoryEncoder,GEOMETRY_MODES,CONTROL_MODES,EXPLORATORY_MODES,assert_actor_disjoint,device_invariant_channels)

G15_SEEDS=(3119,3137,3163,3187,3203,3221)
CLASS_RIDGES=(.05,.2,1.)
PRED_RIDGES=(.05,.2,1.,10.)
WIDTHS=(14,32)


def quality(rows,unknown):
    def count(rs):
        values=dict(n=len(rs),known=sum(y!=unknown for _,y,p in rs),unknown=sum(y==unknown for _,y,p in rs),
                    correct_known=sum(y!=unknown and p==y for _,y,p in rs),wrong_known=sum(y!=unknown and p is not None and p!=y for _,y,p in rs),
                    refused_known=sum(y!=unknown and p is None for _,y,p in rs),false_unknown=sum(y==unknown and p is not None for _,y,p in rs),refused_unknown=sum(y==unknown and p is None for _,y,p in rs))
        return {k:int(v) for k,v in values.items()}
    v=count(rows);groups=defaultdict(list)
    for r in rows:groups[r[0]].append(r)
    vv=[count(z) for z in groups.values()]
    v['participant_macro_known_correct']=float(np.mean([x['correct_known']/x['known'] for x in vv if x['known']]))
    v['participant_macro_unknown_refusal']=float(np.mean([x['refused_unknown']/x['unknown'] for x in vv if x['unknown']]))
    v['participants']=len(vv)
    return v


def utility(q):return .5*(q['correct_known']/q['known']+q['refused_unknown']/q['unknown'])


def threshold(scores,pred,truth,unknown):
    # Same G15 rule: independent CAL only, balanced correct known admissions
    # and unknown refusal, wrong known predictions are not correct admissions.
    scores=np.asarray(scores);pred=np.asarray(pred);truth=np.asarray(truth);known=truth!=unknown
    choices=np.unique(np.r_[-1.,scores,np.nextafter(scores,np.inf),1.])
    def value(t):
        a=scores>=t
        return .5*(np.mean((a&(pred==truth))[known])+np.mean((~a)[~known]))
    return float(max(choices,key=lambda t:(value(t),t)))


def _shuffle_seed(seed,label,row):
    if row.source_version==HAPT_SHA:return seed*10000+int(row.source_group)*100+int(label)
    return int.from_bytes(hashlib.sha256(f'{seed}:{row.source_id}'.encode()).digest()[:8],'little')


def encode_split(encoder,records,*,shuffle=False,seed=0):
    return np.stack([encoder.encode(r,shuffle_seed=_shuffle_seed(seed,a,r) if shuffle or encoder.mode=='g15_shuffled_area' else None) for a,r in records])


def build_encoder(mode,width,fit,cal,held,seed,shuffle=False):
    t0=time.perf_counter();enc=TrajectoryEncoder.fit([r for _,r in fit],mode,width,seed=seed+431)
    xf,xc,xh=[encode_split(enc,s,shuffle=shuffle,seed=seed) for s in (fit,cal,held)]
    return enc,xf,xc,xh,1000*(time.perf_counter()-t0)


def _nearest(queries,w,bank,labels,width):
    # Chunked direct squared Euclidean, same per-coordinate sum as G15;
    # vectorization avoids one Python loop per source candidate.
    scores=[];pred=[]
    for start in range(0,len(queries),32):
        q=queries[start:start+32]@w;ds=np.sum((q[:,None,:]-bank[None,:,:])**2,axis=-1);j=np.argmin(ds,axis=1)
        scores.extend(np.exp(-ds[np.arange(len(j)),j]/(2*width)));pred.extend(labels[j])
    return np.asarray(scores),np.asarray(pred)


def _times(fn,n=5):
    fn();t=[]
    for _ in range(n):
        a=time.perf_counter_ns();fn();t.append((time.perf_counter_ns()-a)/1e6)
    return float(np.median(t))


def _class_arm(mode,width,fit,cal,held,unknown,seed,shuffle=False):
    enc,xf,xc,xh,feature_ms=build_encoder(mode,width,fit,cal,held,seed,shuffle=shuffle)
    mean=xf.mean(0);std=np.maximum(xf.std(0),1e-8);xf,xc,xh=[(x-mean)/std for x in (xf,xc,xh)]
    labels=np.array([a for a,r in fit]);truth=np.array([a for a,r in cal]);choices=[];t0=time.perf_counter()
    for ridge in CLASS_RIDGES:
        cov=np.cov(xf.T)+ridge*np.eye(width);eig,vec=np.linalg.eigh(cov);w=vec/np.sqrt(eig);bank=xf@w
        sc,pred=_nearest(xc,w,bank,labels,width);t=threshold(sc,pred,truth,unknown)
        q=quality([(r.source_group,a,p if s>=t else None) for (a,r),s,p in zip(cal,sc,pred)],unknown)
        choices.append((utility(q),ridge,t,w,bank,q))
    util,ridge,t,w,bank,cq=max(choices,key=lambda x:(x[0],x[1]));fit_ms=1000*(time.perf_counter()-t0)
    sc,pred=_nearest(xh,w,bank,labels,width)
    q=quality([(r.source_group,a,p if s>=t else None) for (a,r),s,p in zip(held,sc,pred)],unknown)
    top=quality([(r.source_group,a,p) for (a,r),p in zip(held,pred)],unknown)
    return dict(mode=mode,width=width,shuffled_extra=shuffle or mode=='g15_shuffled_area',fit_sha256=enc.fit_sha256,feature_bank_numeric_bytes=bank.nbytes,encoder_operator_numeric_bytes=enc.operator_numeric_nbytes,reader_operator_numeric_bytes=mean.nbytes+std.nbytes+w.nbytes,selected_ridge=ridge,threshold=t,cal_utility=util,cal=cq,held=q,held_utility=utility(q),known_top1=top['correct_known'],feature_encode_fit_cal_held_ms=feature_ms,reader_fit_all_ridges_ms=fit_ms,held_query_batch_ms=_times(lambda:_nearest(xh,w,bank,labels,width)),all_cal_choices=[dict(utility=a[0],ridge=a[1],threshold=a[2])for a in choices])


def classify_panel(fit,cal,held,unknown,seed,width,*,diagnostics=True):
    assert_actor_disjoint(*([r for a,r in split] for split in (fit,cal,held)))
    if any(a==unknown for a,r in fit):raise ValueError('omitted activity leaked into FIT')
    rows={m:_class_arm(m,width,fit,cal,held,unknown,seed) for m in GEOMETRY_MODES+CONTROL_MODES}
    # Equal family size, same feature bank and FIT/calibration reader budget.
    # Families selected on CAL, HELD is only reported after freezing selection.
    geom=max(GEOMETRY_MODES,key=lambda m:rows[m]['cal_utility']);control=max(CONTROL_MODES,key=lambda m:rows[m]['cal_utility'])
    chosen=geom if rows[geom]['cal_utility']>rows[control]['cal_utility']+.02 else control
    rows['shuffled_selected_geometry']=_class_arm(geom,width,fit,cal,held,unknown,seed,shuffle=True)
    # Exploratory variant introduced after the initial pilot, deliberately
    # excluded from both equal-family CAL selection and guarded promotion.
    for m in EXPLORATORY_MODES:rows[m]=_class_arm(m,width,fit,cal,held,unknown,seed)
    if diagnostics:
        if width==14:
            for m in ('g15_area','g15_variation','g15_shuffled_area'):rows[m]=_class_arm(m,14,fit,cal,held,unknown,seed)
        # Extra memory direct raw waveform control; not used in equal-byte family selection.
        if width==32:rows['raw_full']=_class_arm('raw_full',200,fit,cal,held,unknown,seed)
    return dict(seed=seed,width=width,unknown=unknown,fit_actors=sorted({r.source_group for a,r in fit}),cal_actors=sorted({r.source_group for a,r in cal}),held_actors=sorted({r.source_group for a,r in held}),fit_rows=len(fit),cal_rows=len(cal),held_rows=len(held),geometry_cal_selected=geom,control_cal_selected=control,guarded_selected=chosen,geometry_held_utility=rows[geom]['held_utility'],control_held_utility=rows[control]['held_utility'],guarded_held_utility=rows[chosen]['held_utility'],rows=rows)


def hapt_records(path):
    events,users=load_hapt(path);records=[];prefix=[];targets={}
    for u in users:
        for a in HAPT_PHRASES:
            ev=events[u,a];x=ev['motion']
            row=ObservedTrajectory(ev['source'],str(u),HAPT_SHA,np.arange(len(x))/50.,x)
            records.append((a,row))
            # Fixed first 16 input samples. Target last 16 and after observation
            # never overlap, full event duration is a target, not a feature.
            if len(x)<32:raise ValueError('HAPT motion too short for nonoverlap future task')
            pr=ObservedTrajectory(ev['source']+':prefix16',str(u),HAPT_SHA,np.arange(16)/50.,x[:16]);prefix.append((a,pr))
            after=ev['after'][:,:3].mean(0);after=after/max(np.linalg.norm(after),1e-12);late=x[-16:]
            targets[pr.source_id]=np.r_[after,late[:,:3].mean(0),np.sqrt(np.mean(late[:,3:]**2,axis=0)),np.log1p(len(x)-16)]
    return records,prefix,targets,users


def hapt_splits(records,u,unknown):
    return ([r for r in records if int(r[1].source_group) in u[:12] and r[0]!=unknown],
            [r for r in records if int(r[1].source_group) in u[12:19]],
            [r for r in records if int(r[1].source_group) in u[19:]])


def _pred_arm(mode,width,fit,cal,held,targets,unknown,seed,shuffle=False):
    enc,xf,xc,xh,feature_ms=build_encoder(mode,width,fit,cal,held,seed,shuffle=shuffle)
    mean=xf.mean(0);std=np.maximum(xf.std(0),1e-8);xf,xc,xh=[(x-mean)/std for x in (xf,xc,xh)]
    yf,yc,yh=[np.stack([targets[r.source_id] for a,r in split])for split in (fit,cal,held)]
    target_mean=yf.mean(0);target_std=np.maximum(yf.std(0),1e-8);yf,yc,yh=[(y-target_mean)/target_std for y in (yf,yc,yh)]
    choices=[];t0=time.perf_counter()
    for ridge in PRED_RIDGES:
        # Same ridge readout on fixed-width descriptors, no target leakage.
        w=np.linalg.solve(xf.T@xf+ridge*np.eye(width),xf.T@yf)
        error=float(np.sqrt(np.mean((xc@w-yc)**2)));choices.append((error,ridge,w))
    cal_error,ridge,w=min(choices,key=lambda x:(x[0],-x[1]));fit_ms=1000*(time.perf_counter()-t0);pred=xh@w;known=np.array([a!=unknown for a,r in held])
    def error(mask):return float(np.sqrt(np.mean((pred[mask]-yh[mask])**2)))
    return dict(mode=mode,width=width,shuffled_extra=shuffle,fit_sha256=enc.fit_sha256,encoder_operator_numeric_bytes=enc.operator_numeric_nbytes,reader_numeric_bytes=mean.nbytes+std.nbytes+target_mean.nbytes+target_std.nbytes+w.nbytes,fit_feature_numeric_bytes=xf.nbytes,cal_rmse=cal_error,held_rmse=error(np.ones(len(held),dtype=bool)),held_known_rmse=error(known),held_omitted_rmse=error(~known),selected_ridge=ridge,feature_encode_fit_cal_held_ms=feature_ms,reader_fit_all_ridges_ms=fit_ms,held_batch_ms=_times(lambda:xh@w),cal_choices=[dict(error=a[0],ridge=a[1]) for a in choices])


def prediction_panel(fit,cal,held,targets,unknown,seed,width):
    assert_actor_disjoint(*([r for a,r in split] for split in (fit,cal,held)))
    rows={m:_pred_arm(m,width,fit,cal,held,targets,unknown,seed) for m in GEOMETRY_MODES+CONTROL_MODES}
    geom=min(GEOMETRY_MODES,key=lambda m:rows[m]['cal_rmse']);control=min(CONTROL_MODES,key=lambda m:rows[m]['cal_rmse'])
    chosen=geom if rows[geom]['cal_rmse']<.98*rows[control]['cal_rmse'] else control
    rows['shuffled_selected_geometry']=_pred_arm(geom,width,fit,cal,held,targets,unknown,seed,shuffle=True)
    for m in EXPLORATORY_MODES:rows[m]=_pred_arm(m,width,fit,cal,held,targets,unknown,seed)
    if width==32:rows['raw_full']=_pred_arm('raw_full',200,fit,cal,held,targets,unknown,seed)
    return dict(seed=seed,width=width,unknown=unknown,fit_actors=sorted({r.source_group for a,r in fit}),cal_actors=sorted({r.source_group for a,r in cal}),held_actors=sorted({r.source_group for a,r in held}),fit_rows=len(fit),cal_rows=len(cal),held_rows=len(held),geometry_cal_selected=geom,control_cal_selected=control,guarded_selected=chosen,geometry_held_rmse=rows[geom]['held_rmse'],control_held_rmse=rows[control]['held_rmse'],guarded_held_rmse=rows[chosen]['held_rmse'],rows=rows)


def run_hapt(path,seeds=G15_SEEDS,widths=WIDTHS):
    records,prefix,targets,users=hapt_records(path);classification=[];prediction=[]
    for seed,unknown in zip(seeds,HAPT_PHRASES):
        u=np.random.default_rng(seed).permutation(users)
        for width in widths:
            classification.append(classify_panel(*hapt_splits(records,u,unknown),unknown,seed,width))
            prediction.append(prediction_panel(*hapt_splits(prefix,u,unknown),targets,unknown,seed,width))
    return dict(source='https://doi.org/10.24432/C54G7M',source_sha256=HAPT_SHA,participants=len(users),events=len(records),classification=classification,prediction=prediction)


def wisdm_records(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    if h.hexdigest()!=WISDM_SHA:raise ValueError('pinned WISDM archive mismatch')
    rows=[];missing=[]
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        for person in range(1600,1651):
            views={}
            for device in ('phone','watch'):
                ap=f'wisdm-dataset/raw/{device}/accel/data_{person}_accel_{device}.txt';gp=f'wisdm-dataset/raw/{device}/gyro/data_{person}_gyro_{device}.txt'
                if ap not in names or gp not in names:continue
                a=parse(z,ap,person);g=parse(z,gp,person)
                for activity in WISDM_PHRASES:
                    if activity not in a or activity not in g:continue
                    wins=aligned_windows(a[activity],g[activity])
                    if len(wins)!=2:continue
                    records=[]
                    for start,x in wins:
                        try:x=device_invariant_channels(x)
                        except ValueError:break
                        t=np.arange(len(x))*DT/1e9
                        records.append(ObservedTrajectory(f'wisdm:{person}:{activity}:{device}:{start}',str(person),WISDM_SHA,t,x))
                    if len(records)==2:views[device,activity]=records
            for activity in WISDM_PHRASES:
                if ('phone',activity) not in views or ('watch',activity) not in views:missing.append((person,activity));continue
                for device in ('phone','watch'):
                    for r in views[device,activity]:rows.append((device,activity,r))
    return rows,missing


def run_wisdm(path,seeds=(41901,41911,41917,41927,41941,41947),widths=WIDTHS):
    records,missing=wisdm_records(path);people=sorted({int(r.source_group) for d,a,r in records});panels=[]
    for seed,unknown in zip(seeds,('A','E','G','K','P','S')):
        u=np.random.default_rng(seed).permutation(people)
        for src,dst in (('phone','watch'),('watch','phone')):
            fit=[(a,r) for d,a,r in records if d==src and int(r.source_group) in u[:21] and a!=unknown]
            cal=[(a,r) for d,a,r in records if d==dst and int(r.source_group) in u[21:36]]
            held=[(a,r) for d,a,r in records if d==dst and int(r.source_group) in u[36:]]
            for width in widths:
                result=classify_panel(fit,cal,held,unknown,seed,width,diagnostics=False);result.update(source_device=src,target_device=dst);panels.append(result)
    return dict(source='https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset',source_sha256=WISDM_SHA,participants=len(people),windows=len(records),paired_actor_activities=len(records)//4,missing_actor_activities=len(missing),classification=panels,scope='Phone/watch paired activity views, separate clocks and device positions, actors disjoint across FIT/CAL/HELD; no identity modelling or independent truth from repeated windows.')


def summarize_classification(panels):
    out={}
    for width in sorted({p['width'] for p in panels}):
        rr=[p for p in panels if p['width']==width]
        report=dict(panels=len(rr),geometry_selected_counts={k:sum(p['geometry_cal_selected']==k for p in rr)for k in GEOMETRY_MODES},control_selected_counts={k:sum(p['control_cal_selected']==k for p in rr)for k in CONTROL_MODES},guarded_geometry_promoted=sum(p['guarded_selected'] in GEOMETRY_MODES for p in rr),geometry_selected_mean_held_utility=float(np.mean([p['geometry_held_utility'] for p in rr])),control_selected_mean_held_utility=float(np.mean([p['control_held_utility'] for p in rr])),guarded_mean_held_utility=float(np.mean([p['guarded_held_utility'] for p in rr])),geometry_held_wins=sum(p['geometry_held_utility']>p['control_held_utility'] for p in rr))
        fields=('known','unknown','correct_known','wrong_known','refused_known','false_unknown','refused_unknown')
        def aggregate_rows(rs):return {**{k:sum(r['held'][k] for r in rs)for k in fields},'known_top1':sum(r['known_top1'] for r in rs),'mean_held_utility':float(np.mean([r['held_utility'] for r in rs])),'mean_cal_utility':float(np.mean([r['cal_utility'] for r in rs])),'mean_feature_bank_bytes':float(np.mean([r['feature_bank_numeric_bytes'] for r in rs])),'mean_encoder_bytes':float(np.mean([r['encoder_operator_numeric_bytes'] for r in rs])),'mean_query_batch_ms':float(np.mean([r['held_query_batch_ms'] for r in rs]))}
        for name in sorted(rr[0]['rows']):report[name]=aggregate_rows([p['rows'][name] for p in rr if name in p['rows']])
        for family,key in (('geometry_CAL_selected','geometry_cal_selected'),('control_CAL_selected','control_cal_selected'),('guarded_CAL_selected','guarded_selected')):
            report[family]=aggregate_rows([p['rows'][p[key]] for p in rr])
        out[str(width)+'D']=report
    return out


def summarize_prediction(panels):
    out={}
    for width in sorted({p['width'] for p in panels}):
        rr=[p for p in panels if p['width']==width]
        report=dict(panels=len(rr),geometry_selected_counts={k:sum(p['geometry_cal_selected']==k for p in rr)for k in GEOMETRY_MODES},control_selected_counts={k:sum(p['control_cal_selected']==k for p in rr)for k in CONTROL_MODES},guarded_geometry_promoted=sum(p['guarded_selected'] in GEOMETRY_MODES for p in rr),geometry_selected_mean_held_rmse=float(np.mean([p['geometry_held_rmse'] for p in rr])),control_selected_mean_held_rmse=float(np.mean([p['control_held_rmse'] for p in rr])),guarded_mean_held_rmse=float(np.mean([p['guarded_held_rmse'] for p in rr])),geometry_held_wins=sum(p['geometry_held_rmse']<p['control_held_rmse'] for p in rr))
        def aggregate_rows(rs):return {k:float(np.mean([r[k] for r in rs]))for k in ('cal_rmse','held_rmse','held_known_rmse','held_omitted_rmse','encoder_operator_numeric_bytes','reader_numeric_bytes','held_batch_ms')}
        for name in sorted(rr[0]['rows']):report[name]=aggregate_rows([p['rows'][name] for p in rr if name in p['rows']])
        for family,key in (('geometry_CAL_selected','geometry_cal_selected'),('control_CAL_selected','control_cal_selected'),('guarded_CAL_selected','guarded_selected')):report[family]=aggregate_rows([p['rows'][p[key]] for p in rr])
        out[str(width)+'D']=report
    return out


def strict_prediction_only(path,seeds=G15_SEEDS,widths=WIDTHS):
    """Additional strict held-action probe: omitted action absent from both FIT
    and CAL in the future prediction task (unlike the primary matched G15
    actor-split protocol, where independent CAL includes unknown examples).
    """
    _,prefix,targets,users=hapt_records(path);panels=[]
    for seed,unknown in zip(seeds,HAPT_PHRASES):
        u=np.random.default_rng(seed).permutation(users)
        fit,cal,held=hapt_splits(prefix,u,unknown);cal=[r for r in cal if r[0]!=unknown]
        if any(a==unknown for a,r in fit+cal):raise AssertionError('omitted future action leaked into model selection')
        for width in widths:panels.append(prediction_panel(fit,cal,held,targets,unknown,seed,width))
    return dict(scope='Additional strict future prediction; omitted activity absent from FIT and CAL, all HELD actors disjoint; no causal/native/HKB claim.',archive_sha256=HAPT_SHA,panels=panels,summary=summarize_prediction(panels))


def run(hapt,wisdm=None,quick=False):
    h=run_hapt(hapt,seeds=G15_SEEDS[:1] if quick else G15_SEEDS)
    result=dict(scope='Detached real observed trajectory classification and early-prefix future outcome prediction; no causal, HKB, native generation, identity or graph claim. Equal predeclared six-arm family CAL budgets and source actors; repeated seed participants not independent cohorts. Segment centroid variants added after pilot, exploratory only and excluded from family selection.',hapt=h,summary_hapt_classification=summarize_classification(h['classification']),summary_hapt_prediction=summarize_prediction(h['prediction']))
    if wisdm:
        w=run_wisdm(wisdm,seeds=(41901,) if quick else (41901,41911,41917,41927,41941,41947));result['wisdm']=w;result['summary_wisdm']={f'{src}_to_{dst}':summarize_classification([p for p in w['classification'] if p['source_device']==src]) for src,dst in (('phone','watch'),('watch','phone'))}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--wisdm',type=Path);p.add_argument('--quick',action='store_true');p.add_argument('--strict-prediction-only',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO09_TRAJECTORY_RESULTS.json'));a=p.parse_args()
    r=strict_prediction_only(a.hapt,seeds=G15_SEEDS[:1] if a.quick else G15_SEEDS) if a.strict_prediction_only else run(a.hapt,a.wisdm,a.quick);a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in r.items() if k.startswith('summary')},indent=2))
