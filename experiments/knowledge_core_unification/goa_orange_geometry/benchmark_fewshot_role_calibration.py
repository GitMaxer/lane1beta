"""GEO24 fixed few-shot paired target support; no full target statistics."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import (COHORT_SHA,eligible_groups,choose_affine,ROLES)
from .external_role_geometry import (MHEALTH_SHA,PAMAP2_SHA,read_cohorts)
from .fewshot_role_calibration import (BUDGETS,support_indices,select_support,support_digest,physical_role_average_prior,choose_local,offset_only)
from .predictive_geometry_uncertainty import group_weights

PANELS=tuple(zip((240901,240907,240913,240921,240927,240933),range(1,7)))
TARGET_CONTROLS=('target_mean','observed_role_mean','target_ridge_std','target_ridge_physical','target_average_prior_std','target_average_prior_physical')
CONTROLS=TARGET_CONTROLS+('source_mean','frozen_source')
TRANSFER=('source_prior_std','source_prior_physical','source_offset')


def source_fits(source):
    rows=[]
    for j in range(3):
        x,y,roles=source.role_views(j);m,fit=choose_affine(x,y,source.actor)
        rows.append(dict(model=m,swapped=m.swap_observed(),fit=fit,roles=roles))
    return rows


def fit_role(support,source,j):
    x,y,r=support.role_views(j)
    if r!=source['roles']:raise ValueError("fixed role slots")
    avg=physical_role_average_prior();m=source['model'];sw=source['swapped']
    models={'frozen_source':m,'frozen_swapped':sw}
    stats={}
    for mode,prior,std in (('target_ridge_std',None,True),('target_ridge_physical',None,False),
         ('target_average_prior_std',avg,True),('target_average_prior_physical',avg,False),
         ('source_prior_std',m,True),('source_prior_physical',m,False),('source_prior_swapped',sw,True)):
        models[mode],stats[mode]=choose_local(x,y,support.actor,prior,std)
    models['source_offset']=offset_only(m,x,y,support.actor)
    return dict(models=models,fit=stats,target_mean=group_weights(support.actor)@y,source_mean=m.my,eval_scale=m.sy,roles=r)


def mse(e,g,mask=None):
    if mask is not None:e=e[mask];g=g[mask]
    return float(group_weights(g)@e)if len(e)else None


def errors_for(cohort,fits,omitted):
    errors={};raw_errors={};poison_exact=0
    for j,f in enumerate(fits):
        x,y,r=cohort.role_views(j)
        if r!=f['roles']:raise ValueError("role inventory")
        p=np.array(cohort.current,copy=True);p[:,j,:]=np.nan
        np.testing.assert_array_equal(x,p[:,r,:].reshape(-1,12));poison_exact+=len(x)
        pred={'source_mean':np.broadcast_to(f['source_mean'],y.shape),'target_mean':np.broadcast_to(f['target_mean'],y.shape),'observed_role_mean':x.reshape(-1,2,6).mean(1)}
        pred.update({k:v.predict(x)for k,v in f['models'].items()})
        for name,val in pred.items():
            raw=val-y
            # Fixed SOURCE training output scale, same all budgets for every
            # evaluator. No target response stats enter comparison units.
            e=np.mean((raw/f['eval_scale'])**2,1);u=np.mean(raw**2,1)
            errors.setdefault(name,[]).append(e);raw_errors.setdefault(name,[]).append(u)
    g=cohort.actor;a=cohort.activity;matched=a<=6;known=matched&(a!=omitted);o=a==omitted;unmatched=a>6
    out={}
    for name,e in errors.items():
        v=np.mean(e,0);u=np.mean(raw_errors[name],0)
        out[name]=dict(matched_mse=mse(v,g,matched),known_mse=mse(v,g,known),omitted_mse=mse(v,g,o),unmatched_mse=mse(v,g,unmatched),all_mse=mse(v,g),
           matched_raw_mse=mse(u,g,matched),known_raw_mse=mse(u,g,known),omitted_raw_mse=mse(u,g,o),unmatched_raw_mse=mse(u,g,unmatched),
           per_actor={str(k):float(np.mean(v[(g==k)&matched]))for k in np.unique(g[matched])},per_role_mse={ROLES[j]:mse(r,g,matched)for j,r in enumerate(e)})
    return dict(rows=len(g),matched_rows=int(matched.sum()),omitted_rows=int(o.sum()),unmatched_rows=int(unmatched.sum()),poison_exact_role_rows=poison_exact,modes=out)


def comparison(cal,held):
    c=cal['modes'];h=held['modes']
    target_control=min(TARGET_CONTROLS,key=lambda k:(c[k]['matched_mse'],k))
    control=min(CONTROLS,key=lambda k:(c[k]['matched_mse'],k))
    transfer=min(TRANSFER,key=lambda k:(c[k]['matched_mse'],k))
    def gate(mode,ctrl):
        def stats(rows):
            x=rows[mode];y=rows[ctrl]
            return dict(relative_mse_gain=(y['matched_mse']-x['matched_mse'])/y['matched_mse'],actors_improved=sum(x['per_actor'][a]<y['per_actor'][a]-1e-12 for a in y['per_actor']))
        cg=stats(c);hg=stats(h);ok=cg['relative_mse_gain']>=.03 and cg['actors_improved']==2;held_ok=hg['relative_mse_gain']>=.03 and hg['actors_improved']>=2
        return dict(mode=mode,control=ctrl,cal=cg,held=hg,cal_promotes=ok,held_gate=held_ok,joint=ok and held_ok)
    return dict(primary=gate('source_prior_std',control),against_target_only=gate('source_prior_std',target_control),best_transfer_CAL=gate(transfer,control),target_control=target_control,control=control)


def panel(source,target,groups,seed,omit):
    selected=np.random.default_rng(seed).permutation(groups);nfit=len(selected)-5
    fg=selected[:nfit];cg=selected[nfit:nfit+2];hg=selected[nfit+2:]
    sf=(source.activity<=6)&(source.activity!=omit)
    c=target.subset(np.isin(target.actor,cg)&(target.activity<=6)&(target.activity!=omit))
    h=target.subset(np.isin(target.actor,hg))
    s=source.subset(sf);start=time.perf_counter();source_models=source_fits(s);source_fit_ms=(time.perf_counter()-start)*1e3
    ix=support_indices(target.actor,target.activity,target.start,fg,omit,seed)
    for small,big in ((2,4),(4,8)):
        if not set(ix[small])<=set(ix[big]):raise AssertionError("nested support expected")
    rows={}
    full_fit_inventory_count=int(np.sum(np.isin(target.actor,fg)&(target.activity<=6)&(target.activity!=omit)))
    for budget in BUDGETS:
        support,proof=select_support(target,ix[budget]);counts={str(a):int(np.sum(support.actor==a))for a in fg}
        if set(counts.values())!={budget} or np.any(support.activity==omit)or np.any(support.activity>6):raise AssertionError("exact target support")
        start=time.perf_counter();fits=[fit_role(support,source_models[j],j)for j in range(3)];fit_ms=(time.perf_counter()-start)*1e3
        cal=errors_for(c,fits,omit);held=errors_for(h,fits,omit)
        rows[str(budget)]=dict(target_support_rows=len(support.actor),support_counts=counts,support_indices=ix[budget].tolist(),
             support_slots=[dict(actor=int(a),activity=int(k),start_s=float(t))for a,k,t in zip(support.actor,support.activity,support.start)],
             support_sha256=support_digest(support),poison_unselected_all_rows=proof,unselected_fit_inventory_rows=full_fit_inventory_count-len(support.actor),
             fit_ms=fit_ms,roles=[dict(role=ROLES[j],fit=f['fit'],numeric_bytes={k:v.nbytes for k,v in f['models'].items()},
             coefficients={k:{field:getattr(v,field).tolist()for field in ('mx','sx','my','sy','W','b')}for k,v in f['models'].items()})for j,f in enumerate(fits)],
             cal=cal,held=held,compare=comparison(cal,held))
    return dict(seed=seed,omitted=omit,source_fit_groups=np.unique(s.actor).tolist(),target_fit_groups=fg.tolist(),target_cal_groups=cg.tolist(),target_held_groups=hg.tolist(),source_fit_rows=len(s.actor),source_fit_ms=source_fit_ms,
       source_fit=[dict(role=ROLES[j],fit=r['fit'],fixed_eval_scale=r['model'].sy.tolist(),numeric_bytes=r['model'].nbytes)for j,r in enumerate(source_models)],target_full_fit_inventory_rows=full_fit_inventory_count,budgets=rows)


def summary(panels):
    avg=lambda a:float(np.mean([v for v in a if v is not None]))if any(v is not None for v in a)else None
    out={}
    for b in BUDGETS:
        bb=str(b);p=[r['budgets'][bb]for r in panels];modes={}
        for name in p[0]['held']['modes']:
            rr=[v['held']['modes'][name]for v in p]
            modes[name]={k:avg([x[k]for x in rr])for k in ('matched_mse','known_mse','omitted_mse','unmatched_mse','matched_raw_mse','omitted_raw_mse','unmatched_raw_mse')}
        def gate(name):
            r=[v['compare'][name]for v in p]
            return dict(cal_promotes=sum(v['cal_promotes']for v in r),held_gates=sum(v['held_gate']for v in r),joint=sum(v['joint']for v in r),
                        selected=[v['mode']for v in r],controls=[v['control']for v in r],mean_control_mse=avg([v['held']['modes'][g['control']]['matched_mse']for v,g in zip(p,r)]),mean_mode_mse=avg([v['held']['modes'][g['mode']]['matched_mse']for v,g in zip(p,r)]))
        out[bb]=dict(target_support_rows=sum(v['target_support_rows']for v in p),source_training_rows=sum(r['source_fit_rows']for r in panels),mean_fit_ms=avg([v['fit_ms']for v in p]),primary=gate('primary'),against_target_only=gate('against_target_only'),best_transfer_CAL=gate('best_transfer_CAL'),modes=modes)
    return dict(panels=len(panels),held_rows=sum(p['budgets']['4']['held']['rows']for p in panels),held_matched_rows=sum(p['budgets']['4']['held']['matched_rows']for p in panels),held_omitted_rows=sum(p['budgets']['4']['held']['omitted_rows']for p in panels),held_unmatched_rows=sum(p['budgets']['4']['held']['unmatched_rows']for p in panels),mean_source_fit_ms=avg([p['source_fit_ms']for p in panels]),budgets=out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cohorts',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO24_FEWSHOT_ROLE_RESULTS.json'));ar=parser.parse_args()
    co=read_cohorts(ar.cohorts,COHORT_SHA);s=co['mhealth'];t=co['pamap2'];groups,inventory=eligible_groups(t);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        r=panel(s,t,groups,seed,omit);rows.append(r);print(seed,omit,{b:v['compare']['primary']for b,v in r['budgets'].items()},flush=True)
    obj=dict(scope='Few-shot independent cohort role inference under fixed acquisition; no observed target/HKB/native, causal or clinical claim.',mhealth_archive_sha256=MHEALTH_SHA,pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,eligible_target_groups=groups.tolist(),quick=ar.quick,panels=rows,summary=summary(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
