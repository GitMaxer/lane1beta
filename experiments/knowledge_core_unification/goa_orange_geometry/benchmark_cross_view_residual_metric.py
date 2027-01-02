"""GEO27 source-only cross-view metric transfer; target teacher held exclusively."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import COHORT_SHA,eligible_groups,ROLES
from .external_role_geometry import PAMAP2_SHA,read_cohorts
from .predictive_geometry_uncertainty import group_weights
from .cross_view_residual_metric import (MODES,RIDGES,observed_pair,source_scale,triplets,deltas,other_teacher,teacher_digest,fit_metric)

PANELS=tuple(zip((270901,270907,270913,270921,270927,270933),(1,3,5,7,12,24)))
CONTROL=tuple(m for m in MODES if m!='learned_rank1')
EQUAL_CONTROL=tuple(m for m in CONTROL if m not in ('whitened','full_psd'))
FIXED=('euclidean','raw_euclidean','whitened')


def accuracy(m,g,take=None):
    if take is not None:m,g=m[take],g[take]
    if not len(m):return None
    h=np.where(m>1e-12,1.,np.where(m<-1e-12,0.,.5))
    return float(group_weights(g)@h)


def eval_margin(m,g):
    return dict(accuracy=accuracy(m,g),per_actor={str(a):accuracy(m,g,g==a)for a in np.unique(g)},
      count=len(g),ties=int(np.sum(abs(m)<=1e-12)),correct=int(np.sum(m>1e-12)),wrong=int(np.sum(m< -1e-12)))


def source_role_fit(fit,cal,fa,fb,fg,ca,cb,cg,scales,role,seed):
    n,f,ok=other_teacher(fa,fb,role);cn,cf,co=other_teacher(ca,cb,role)
    if not len(n)or not len(cn):raise ValueError("actual source teacher support")
    if len(np.unique(fg[ok]))<2 or len(np.unique(cg[co]))!=2:raise ValueError("disjoint source teacher group support")
    source_x=fit.values[:,role,:]/scales[role]
    out={};records={}
    for mode in MODES:
        start=time.perf_counter();choices=[]
        for ridge in ((.02,)if mode in FIXED else RIDGES):
            m,st=fit_metric(mode,n,f,fg[ok],fa[:,role,:],fb[:,role,:],fg,source_x,fit.actors,scales[role],ridge,seed)
            score=m.distance(cf)-m.distance(cn)
            choices.append((accuracy(score,cg[co]),ridge,m,st))
        val,ridge,m,st=max(choices,key=lambda a:(a[0],-a[1]));out[mode]=m
        records[mode]=dict(ridge=None if mode in FIXED else ridge,fit=st,fit_choices=[dict(accuracy=a,ridge=l,converged=s['converged'])for a,l,_,s in choices],
             cal=eval_margin(m.distance(cf)-m.distance(cn),cg[co]),numeric_bytes_incl_norm=m.nbytes,scale_bytes=scales[role].nbytes,coefficients=m.coeff.tolist(),normalizer=m.norm,fit_cal_ms=(time.perf_counter()-start)*1e3)
    return out,dict(source_role=fit.roles[role],teacher_role=fit.roles[1-role],fit_teacher_count=int(ok.sum()),cal_teacher_count=int(co.sum()),
                    fit_teacher_sha256=teacher_digest(n,f,fg[ok]),cal_teacher_sha256=teacher_digest(cn,cf,cg[co]),modes=records)


def fit_context(fit,cal,seed,metric_seed=None):
    """Only ObservedPair values/metadata, no target or future argument."""
    sc=source_scale(fit);tf,fg=triplets(fit,128,seed+7);tc,cg=triplets(cal,128,seed+17)
    fa,fb=deltas(fit,tf,sc);ca,cb=deltas(cal,tc,sc)
    models=[];records=[]
    model_seed=seed if metric_seed is None else metric_seed
    for role in (0,1):
        m,r=source_role_fit(fit,cal,fa,fb,fg,ca,cb,cg,sc,role,model_seed+role*7919);models.append(m);records.append(r)
    return dict(models=models,fit_records=records,scales=sc,fit_digest=fit.digest,cal_digest=cal.digest,fit_triples=tf,cal_triples=tc)


def held_context(held,target_future,fits,seed,omitted):
    """Measured target relation teacher evaluated ONLY after source selection."""
    T,g=triplets(held,256,seed+27);a,b=deltas(held,T,fits['scales'])
    q,p,r=T.T;y=np.asarray(target_future,float)
    if y.shape!=(len(held.actors),6)or not np.isfinite(y).all():raise ValueError("actual held target descriptors")
    d1=np.sum((y[p]-y[q])**2,1);d2=np.sum((y[r]-y[q])**2,1);v=abs(d1-d2)>.05*(d1+d2);sgn=np.where(d2>d1,1.,-1.)
    s1=np.sum(a*a,2);s2=np.sum(b*b,2);reliable=abs(s1-s2)>.05*(s1+s2)
    agree=np.all(reliable,1)&((s2[:,0]>s1[:,0])==(s2[:,1]>s1[:,1]))
    disagree=np.all(reliable,1)&((s2[:,0]>s1[:,0])!=(s2[:,1]>s1[:,1]))
    modes={}
    for mode in MODES:
        m=fits['models'];st=time.perf_counter()
        D1=m[0][mode].distance(a[:,0,:])+m[1][mode].distance(a[:,1,:])
        D2=m[0][mode].distance(b[:,0,:])+m[1][mode].distance(b[:,1,:])
        ms=(time.perf_counter()-st)*1e3;margin=(D2-D1)*sgn
        src=[]
        for role in (0,1):
            n,f,k=other_teacher(a,b,role);metric=m[role][mode]
            src.append(eval_margin(metric.distance(f)-metric.distance(n),g[k]))
        out=eval_margin(margin[v],g[v])
        out.update(known_accuracy=accuracy(margin,g,v&(held.activities[q]!=omitted)),
                   omitted_accuracy=accuracy(margin,g,v&(held.activities[q]==omitted)),
                   source_agree_target_accuracy=accuracy(margin,g,v&agree),
                   source_disagree_target_accuracy=accuracy(margin,g,v&disagree))
        modes[mode]=dict(target=out,source_held=src,pair_read_ms=ms)
    return dict(held_view_digest=held.digest,teacher_count=int(v.sum()),omitted_teacher_count=int(np.sum(v&(held.activities[q]==omitted))),source_agree_target_count=int(np.sum(v&agree)),source_disagree_target_count=int(np.sum(v&disagree)),all_target_triplets=len(T),triples=T.tolist(),modes=modes)


def source_poison(current,actors,activities,starts,target):
    # No target future argument/API. Current target can be arbitrarily
    # unavailable, and source view digest must be identical.
    baseline=observed_pair(current,actors,activities,starts,target)
    p=np.array(current,copy=True);p[:,target,:]=np.nan
    altered=observed_pair(p,actors,activities,starts,target)
    if baseline.digest!=altered.digest:raise AssertionError("withheld current target leaked")
    return baseline


def aggregate(ctx,mode,which):
    if which=='cal':
        rr=[r['fit_records'][j]['modes'][mode]['cal']for r in ctx for j in (0,1)]
    elif which=='target':
        rr=[r['held']['modes'][mode]['target']for r in ctx]
    elif which=='source_held':
        rr=[r['held']['modes'][mode]['source_held'][j]for r in ctx for j in (0,1)]
    else:raise ValueError("evaluation source")
    actors=sorted(set(a for r in rr for a in r['per_actor']))
    avg=lambda k:float(np.mean([r[k]for r in rr if r.get(k)is not None]))if any(r.get(k)is not None for r in rr)else None
    return dict(accuracy=avg('accuracy'),per_actor={a:float(np.mean([r['per_actor'][a]for r in rr if a in r['per_actor']]))for a in actors},
          known_accuracy=avg('known_accuracy'),omitted_accuracy=avg('omitted_accuracy'),source_agree_target_accuracy=avg('source_agree_target_accuracy'),source_disagree_target_accuracy=avg('source_disagree_target_accuracy'))


def gate(modes,contexts,controls):
    control=max(controls,key=lambda k:(modes[k]['cal']['accuracy'],k))
    def g(part):
        a=modes['learned_rank1'][part];b=modes[control][part]
        return dict(gain=a['accuracy']-b['accuracy'],actors_improved=sum(a['per_actor'][i]>b['per_actor'][i]+1e-12 for i in b['per_actor']))
    c=g('cal');h=g('target');conv=all(r['modes']['learned_rank1']['fit']['converged']for t in contexts for r in t['fit_records'])
    cp=c['gain']>=.03 and c['actors_improved']==2 and conv;hp=h['gain']>=.03 and h['actors_improved']>=2 and conv
    return dict(control=control,cal=c,held=h,converged=conv,cal_promotes=cp,held_gate=hp,joint=cp and hp)


def panel(cohort,eligible,seed,omitted):
    chosen=np.random.default_rng(seed).permutation(eligible)
    fm=np.isin(cohort.actor,chosen[:3])&(cohort.activity!=omitted);cm=np.isin(cohort.actor,chosen[3:5])&(cohort.activity!=omitted);hm=np.isin(cohort.actor,chosen[5:])
    # Deliberately never subset/access cohort.future for FIT or CAL.
    def source(mask,target):
        return source_poison(cohort.current[mask],cohort.actor[mask],cohort.activity[mask],cohort.start[mask],target)
    start=time.perf_counter();contexts=[];fit_objs=[]
    for target in range(3):
        fv=source(fm,target);cv=source(cm,target);hv=source(hm,target)
        # No measured target future argument until all modes frozen.
        obj=fit_context(fv,cv,seed,seed+target*10007);fit_objs.append((hv,obj))
        contexts.append(dict(target=ROLES[target],observed_slots=list(fv.roles),fit_digest=obj['fit_digest'],cal_digest=obj['cal_digest'],scales=obj['scales'].tolist(),fit_records=obj['fit_records'],fit_triples=obj['fit_triples'].tolist(),cal_triples=obj['cal_triples'].tolist(),
                     poison_fit_cal_source_rows=len(fv.actors)+len(cv.actors),poison_held_source_rows=len(hv.actors)))
    fit_ms=(time.perf_counter()-start)*1e3
    # Freeze strongest control exclusively on CAL source views before reading
    # any missing measured target label.
    cal_modes={name:{'cal':aggregate(contexts,name,'cal')}for name in MODES}
    primary_control=max(CONTROL,key=lambda k:(cal_modes[k]['cal']['accuracy'],k))
    equal_control=max(EQUAL_CONTROL,key=lambda k:(cal_modes[k]['cal']['accuracy'],k))
    for target,(hv,obj) in enumerate(fit_objs):contexts[target]['held']=held_context(hv,cohort.future[hm,target,:],obj,seed,omitted)
    for key in ('fit_triples','cal_triples'):
        if any(t[key]!=contexts[0][key]for t in contexts[1:]):raise AssertionError('paired context triplet inventory differs')
    if any(t['held']['triples']!=contexts[0]['held']['triples']for t in contexts[1:]):raise AssertionError('held context triplet inventory differs')
    modes={name:{part:aggregate(contexts,name,part)for part in ('cal','source_held','target')}for name in MODES}
    primary=gate(modes,contexts,CONTROL);equal=gate(modes,contexts,EQUAL_CONTROL)
    if primary['control']!=primary_control or equal['control']!=equal_control:raise AssertionError("CAL control changed after target observation")
    return dict(seed=seed,omitted_activity=omitted,fit_groups=chosen[:3].tolist(),cal_groups=chosen[3:5].tolist(),held_groups=chosen[5:].tolist(),fit_rows=int(fm.sum()),cal_rows=int(cm.sum()),held_rows=int(hm.sum()),fit_cal_ms=fit_ms,contexts=contexts,modes=modes,primary=primary,equal_budget=equal)


def summary(rows):
    avg=lambda a:float(np.mean([v for v in a if v is not None]))if any(v is not None for v in a)else None
    modes={}
    for name in MODES:
        modes[name]={part:{k:avg([p['modes'][name][part][k]for p in rows])for k in ('accuracy','known_accuracy','omitted_accuracy','source_agree_target_accuracy','source_disagree_target_accuracy')}for part in ('cal','source_held','target')}
    return dict(panels=len(rows),held_rows=sum(p['held_rows']for p in rows),held_target_teachers=sum(t['held']['teacher_count']for p in rows for t in p['contexts']),held_target_omitted_teachers=sum(t['held']['omitted_teacher_count']for p in rows for t in p['contexts']),held_source_agree_target_teachers=sum(t['held']['source_agree_target_count']for p in rows for t in p['contexts']),held_source_disagree_target_teachers=sum(t['held']['source_disagree_target_count']for p in rows for t in p['contexts']),poison_fit_cal_source_rows=sum(t['poison_fit_cal_source_rows']for p in rows for t in p['contexts']),poison_held_source_rows=sum(t['poison_held_source_rows']for p in rows for t in p['contexts']),
        primary=dict(cal_promotes=sum(p['primary']['cal_promotes']for p in rows),held_gates=sum(p['primary']['held_gate']for p in rows),joint=sum(p['primary']['joint']for p in rows),selected_control_target_accuracy=avg([p['modes'][p['primary']['control']]['target']['accuracy']for p in rows]),controls=[p['primary']['control']for p in rows]),
        equal_budget=dict(cal_promotes=sum(p['equal_budget']['cal_promotes']for p in rows),held_gates=sum(p['equal_budget']['held_gate']for p in rows),joint=sum(p['equal_budget']['joint']for p in rows),selected_control_target_accuracy=avg([p['modes'][p['equal_budget']['control']]['target']['accuracy']for p in rows]),controls=[p['equal_budget']['control']for p in rows]),modes=modes)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cohorts',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO27_SOURCE_RELATION_TRANSFER_RESULTS.json'));ar=parser.parse_args()
    c=read_cohorts(ar.cohorts,COHORT_SHA)['pamap2'];eligible,_=eligible_groups(c);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        p=panel(c,eligible,seed,omit);rows.append(p);print(seed,omit,p['primary'],p['equal_budget'],flush=True)
    obj=dict(scope='Other-observed-role neighborhood teacher, missing role target observed only in HELD evaluator; relation proxy not fact, native/HKB authority, pose, clinical or causal claim.',pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,quick=ar.quick,panels=rows,summary=summary(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
