"""GEO23 frozen role priors and same-budget target fitting on external PAMAP2."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .external_role_geometry import (MHEALTH_SHA,PAMAP2_SHA,read_cohorts,fit_affine,scale)
from .predictive_geometry_uncertainty import group_weights

PANELS=tuple(zip((230901,230907,230913,230921,230927,230933),range(1,7)))
RIDGES=(.01,.1,1.,10.)
CONTROLS=('target_mean','source_mean','observed_role_mean','target_affine','frozen_source','frozen_swapped','prior_swapped')
ROLES=('chest','ankle','distal_arm')
COHORT_SHA='bad7ef5f55795454b2784cec24d21264c80d9bbc1016bdd79615bafd59b96485'


def choose_affine(x,y,g,prior=None):
    """Nested local leave-one-source-group-out, fold-local target scales."""
    choices=[]
    for ridge in RIDGES:
        vals=[]
        for actor in np.unique(g):
            v=g==actor;t=~v;m=fit_affine(x[t],y[t],g[t],ridge,prior)
            e=np.mean(((y[v]-m.predict(x[v]))/m.sy)**2)
            vals.append(float(e))
        choices.append((float(np.mean(vals)),ridge))
    val,ridge=min(choices,key=lambda a:(a[0],a[1]))
    start=time.perf_counter();m=fit_affine(x,y,g,ridge,prior);ms=(time.perf_counter()-start)*1e3
    return m,dict(ridge=ridge,fit_cv_mse=val,choices=choices,final_fit_ms=ms,numeric_bytes=m.nbytes)


def eligible_groups(pamap):
    groups=[];inventory={}
    for actor in np.unique(pamap.actor):
        acts=sorted(int(v)for v in np.unique(pamap.activity[pamap.actor==actor]))
        common=[a for a in acts if a<=6]
        inventory[str(actor)]=dict(all_activities=acts,shared_name_activities=common,rows=int(np.sum(pamap.actor==actor)),eligible=len(common)>=4)
        if len(common)>=4:groups.append(int(actor))
    return np.array(groups),inventory


def role_fit(source,target_fit,j):
    x,y,roles=source.role_views(j);xt,yt,rt=target_fit.role_views(j)
    if roles!=rt:raise ValueError("fixed approximate role slots")
    source_model,sm=choose_affine(x,y,source.actor)
    swapped=source_model.swap_observed()
    target_model,tm=choose_affine(xt,yt,target_fit.actor)
    prior_model,pm=choose_affine(xt,yt,target_fit.actor,source_model)
    prior_swap,ps=choose_affine(xt,yt,target_fit.actor,swapped)
    mx,sx=scale(xt,target_fit.actor);my,sy=scale(yt,target_fit.actor)
    # Evaluation-only comparison in target FIT physical units/scales; frozen
    # source predictors never receive these quantities.
    src_x_mu,src_x_s=scale(x,source.actor);src_y_mu,src_y_s=scale(y,source.actor)
    shift=dict(source_input_mean=src_x_mu.tolist(),source_input_scale=src_x_s.tolist(),target_input_mean=mx.tolist(),target_input_scale=sx.tolist(),
          source_target_mean=src_y_mu.tolist(),source_target_scale=src_y_s.tolist(),target_target_mean=my.tolist(),target_target_scale=sy.tolist(),
          source_standardized_input_mean_shift_l2=float(np.linalg.norm((mx-src_x_mu)/src_x_s)),
          source_standardized_target_mean_shift_l2=float(np.linalg.norm((my-src_y_mu)/src_y_s)),
          input_scale_ratio_min=float(np.min(sx/src_x_s)),input_scale_ratio_max=float(np.max(sx/src_x_s)),target_scale_ratio_min=float(np.min(sy/src_y_s)),target_scale_ratio_max=float(np.max(sy/src_y_s)))
    return dict(models={'frozen_source':source_model,'frozen_swapped':swapped,'target_affine':target_model,'prior_transfer':prior_model,'prior_swapped':prior_swap},
                source_mean=src_y_mu,target_mean=my,eval_target_scale=sy,role_slots=roles,shift=shift,
                fit={'source':sm,'target':tm,'prior_transfer':pm,'prior_swapped':ps})


def grouped_mse(e,g,mask=None):
    if mask is not None:e=e[mask];g=g[mask]
    return float(group_weights(g)@e)if len(e)else None


def errors_for(cohort,fits,omitted):
    mode_errors={}
    poison_exact=0
    for j,f in enumerate(fits):
        x,y,roles=cohort.role_views(j)
        if roles!=f['role_slots']:raise ValueError("role mismatch")
        poisoned=np.array(cohort.current,copy=True);poisoned[:,j,:]=np.nan
        np.testing.assert_array_equal(x,poisoned[:,roles,:].reshape(-1,12))
        poison_exact+=len(x)
        pred={'source_mean':np.broadcast_to(f['source_mean'],y.shape),'target_mean':np.broadcast_to(f['target_mean'],y.shape),'observed_role_mean':x.reshape(-1,2,6).mean(1)}
        pred.update({k:v.predict(x)for k,v in f['models'].items()})
        for mode,estimate in pred.items():
            e=np.mean(((estimate-y)/f['eval_target_scale'])**2,axis=1)
            mode_errors.setdefault(mode,[]).append(e)
    groups=cohort.actor;activity=cohort.activity
    matched=activity<=6;known=matched&(activity!=omitted);held_out=activity==omitted;unmatched=activity>6
    out={}
    for name,rr in mode_errors.items():
        e=np.mean(rr,axis=0);m=grouped_mse(e,groups,matched)
        out[name]=dict(matched_mse=m,matched_rmse=float(np.sqrt(m))if m is not None else None,known_mse=grouped_mse(e,groups,known),omitted_mse=grouped_mse(e,groups,held_out),unmatched_mse=grouped_mse(e,groups,unmatched),all_mse=grouped_mse(e,groups),
            per_actor={str(a):float(np.mean(e[(groups==a)&matched]))for a in np.unique(groups[matched])},
            per_role_mse={ROLES[j]:grouped_mse(er,groups,matched)for j,er in enumerate(rr)})
    return dict(rows=len(groups),matched_rows=int(matched.sum()),known_rows=int(known.sum()),omitted_rows=int(held_out.sum()),unmatched_rows=int(unmatched.sum()),poison_exact_role_rows=poison_exact,modes=out)


def panel(source,target,groups,seed,omit):
    selected=np.random.default_rng(seed).permutation(groups)
    nfit=len(selected)-5
    if nfit<2:raise ValueError("target FIT needs independent participants")
    tf=np.isin(target.actor,selected[:nfit])&(target.activity<=6)&(target.activity!=omit)
    tc=np.isin(target.actor,selected[nfit:nfit+2])&(target.activity<=6)&(target.activity!=omit)
    th=np.isin(target.actor,selected[nfit+2:])
    sf=(source.activity<=6)&(source.activity!=omit)
    s=source.subset(sf);f=target.subset(tf);c=target.subset(tc);h=target.subset(th)
    if tuple(len(np.unique(v.actor))for v in (f,c,h))!=(nfit,2,3):raise ValueError("actor split support")
    start=time.perf_counter();fits=[role_fit(s,f,j)for j in range(3)];fit_ms=(time.perf_counter()-start)*1e3
    cal=errors_for(c,fits,omit);held=errors_for(h,fits,omit)
    cm=cal['modes'];hm=held['modes'];control=min(CONTROLS,key=lambda k:(cm[k]['matched_mse'],k))
    def compare(m):
        p=m['prior_transfer'];v=m[control]
        return dict(relative_mse_gain=(v['matched_mse']-p['matched_mse'])/v['matched_mse'],
                    actors_improved=sum(p['per_actor'][a]<v['per_actor'][a]-1e-12 for a in v['per_actor']))
    cg=compare(cm);hg=compare(hm)
    cp=cg['relative_mse_gain']>=.03 and cg['actors_improved']==2
    hp=hg['relative_mse_gain']>=.03 and hg['actors_improved']>=2
    xh=h.role_views(0)[0];start=time.perf_counter()
    for _ in range(5):fits[0]['models']['prior_transfer'].predict(xh)
    read_ms=(time.perf_counter()-start)*1e3/5
    return dict(seed=seed,omitted_common_name=omit,source_fit_groups=np.unique(s.actor).tolist(),target_fit_groups=np.unique(f.actor).tolist(),target_cal_groups=np.unique(c.actor).tolist(),target_held_groups=np.unique(h.actor).tolist(),source_fit_rows=len(s.actor),target_fit_rows=len(f.actor),fit_ms=fit_ms,held_role_read_ms=read_ms,
                role_fits=[dict(role=ROLES[j],observed_slots=list(r['role_slots']),fit=r['fit'],shift=r['shift'],retained_bytes={k:v.nbytes for k,v in r['models'].items()},coefficients={k:{field:getattr(v,field).tolist()for field in ('mx','sx','my','sy','W','b')}for k,v in r['models'].items()})for j,r in enumerate(fits)],
                cal=cal,held=held,compare=dict(control=control,cal=cg,held=hg,cal_promotes=cp,held_gate=hp,joint=cp and hp,guarded_policy='prior_transfer'if cp else control))


def summary(rows):
    avg=lambda a:float(np.mean([v for v in a if v is not None]))if any(v is not None for v in a)else None
    modes={}
    for k in rows[0]['held']['modes']:
        rr=[p['held']['modes'][k]for p in rows]
        modes[k]={m:avg([v[m]for v in rr])for m in ('matched_mse','matched_rmse','known_mse','omitted_mse','unmatched_mse','all_mse')}
        modes[k]['per_role_mse']={j:avg([v['per_role_mse'][j]for v in rr])for j in ROLES}
    return dict(panels=len(rows),held_rows=sum(p['held']['rows']for p in rows),held_matched_rows=sum(p['held']['matched_rows']for p in rows),held_omitted_rows=sum(p['held']['omitted_rows']for p in rows),held_unmatched_rows=sum(p['held']['unmatched_rows']for p in rows),cal_poison_exact_role_rows=sum(p['cal']['poison_exact_role_rows']for p in rows),held_poison_exact_role_rows=sum(p['held']['poison_exact_role_rows']for p in rows),cal_promotions=sum(p['compare']['cal_promotes']for p in rows),held_gates=sum(p['compare']['held_gate']for p in rows),joint=sum(p['compare']['joint']for p in rows),mean_cal_selected_control_mse=avg([p['held']['modes'][p['compare']['control']]['matched_mse']for p in rows]),modes=modes)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cohorts',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO23_EXTERNAL_ROLE_RESULTS.json'));ar=parser.parse_args()
    co=read_cohorts(ar.cohorts,COHORT_SHA);s=co['mhealth'];t=co['pamap2'];groups,inventory=eligible_groups(t)
    if len(groups)<7:raise ValueError("independent target actor support inadequate")
    rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        r=panel(s,t,groups,seed,omit);rows.append(r);print(seed,omit,r['compare'],flush=True)
    obj=dict(scope='Independent external device/placement stress; estimated next-window target geometry not observation, no health/causal/native/HKB claim.',mhealth_archive_sha256=MHEALTH_SHA,pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,source_rows=len(s.actor),target_rows=len(t.actor),target_actor_inventory=inventory,eligible_target_groups=groups.tolist(),quick=ar.quick,panels=rows,summary=summary(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
