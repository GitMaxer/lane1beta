"""GEO26 same-domain source-gated orientation under exactly matched map budget."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import COHORT_SHA,eligible_groups,ROLES
from .external_role_geometry import PAMAP2_SHA,read_cohorts
from .predictive_geometry_uncertainty import group_weights
from .local_gated_orientation import RIDGES,fit_orientation

PANELS=tuple(zip((260901,260907,260913,260921,260927,260933),(2,3,7,13,16,17)))
MODES=('global','static_rank4','gated_role','gated_energy','local','piecewise')
CONTROLS=('global','static_rank4','gated_role','gated_energy','target_mean','observed_role_mean')


def choose(x,y,g,mode,seed):
    """Actor LOAO in FIT only; each fold own gate and standardization."""
    candidates=[]
    for i,ridge in enumerate(RIDGES):
        vals=[];stats=[]
        for actor in np.unique(g):
            take=g==actor
            m,st=fit_orientation(x[~take],y[~take],g[~take],mode,ridge,seed+int(actor)*1009+i*97)
            vals.append(float(np.mean((m.predict(x[take])-y[take])**2)));stats.append(st)
        candidates.append(dict(ridge=ridge,raw_mse=float(np.mean(vals)),inner_folds=stats))
    choice=min(candidates,key=lambda r:(r['raw_mse'],r['ridge']))
    st=time.perf_counter();m,status=fit_orientation(x,y,g,mode,choice['ridge'],seed+99991)
    return m,dict(ridge=choice['ridge'],fit_cv_raw_mse=choice['raw_mse'],all_cv=candidates,final_fit_ms=(time.perf_counter()-st)*1e3,final=status,numeric_bytes=m.nbytes,map_coefficients=m.map_coefficients,residual_norms=m.residual_norms)


def role_fits(fit,j,seed):
    x,y,r=fit.role_views(j);m={};stats={}
    for mode in MODES:m[mode],stats[mode]=choose(x,y,fit.actor,mode,seed+j*7919)
    w=group_weights(fit.actor);my=w@y
    sy=np.maximum(np.sqrt(w@((y-my)**2)),.05)
    a=m['local'].gate(x)
    return dict(models=m,fit=stats,target_mean=my,eval_scale=sy,role_slots=r,gate_fit=dict(q=m['local'].gate.q,h=m['local'].gate.h,min=float(a.min()),max=float(a.max()),mean=float(w@a),fraction_low=float(w@(a<.5))))


def mse(e,g,mask=None):
    if mask is not None:e=e[mask];g=g[mask]
    return float(group_weights(g)@e)if len(e)else None


def errors_for(cohort,models,omitted):
    errors={};raw_errors={};poison_exact=0;gate_span={};timings={}
    for j,f in enumerate(models):
        x,y,r=cohort.role_views(j)
        if r!=f['role_slots']:raise ValueError("fixed observed slots")
        p=np.array(cohort.current,copy=True);p[:,j,:]=np.nan
        np.testing.assert_array_equal(x,p[:,r,:].reshape(-1,12));poison_exact+=len(x)
        pred={'target_mean':np.broadcast_to(f['target_mean'],y.shape),'observed_role_mean':x.reshape(-1,2,6).mean(1)}
        tt={}
        for k,m in f['models'].items():
            st=time.perf_counter();pred[k]=m.predict(x);tt[k]=(time.perf_counter()-st)*1e3
        pred['local_base_only']=f['models']['local'].predict(x,'base')
        pred['local_gate_reversed']=f['models']['local'].predict(x,'reverse')
        a=f['models']['local'].gate(x);g=group_weights(cohort.actor)
        gate_span[ROLES[j]]=dict(min=float(a.min()),max=float(a.max()),mean=float(g@a),fraction_low=float(g@(a<.5)))
        timings[ROLES[j]]=tt
        for k,val in pred.items():
            raw=val-y;e=np.mean((raw/f['eval_scale'])**2,1);u=np.mean(raw**2,1)
            errors.setdefault(k,[]).append(e);raw_errors.setdefault(k,[]).append(u)
    g=cohort.actor;a=cohort.activity;known=a!=omitted;o=a==omitted
    out={}
    for k,e in errors.items():
        v=np.mean(e,0);u=np.mean(raw_errors[k],0)
        out[k]=dict(mse=mse(v,g),known_mse=mse(v,g,known),omitted_mse=mse(v,g,o),raw_mse=mse(u,g),
                    per_actor={str(z):float(np.mean(v[g==z]))for z in np.unique(g)},per_role_mse={ROLES[j]:mse(q,g)for j,q in enumerate(e)})
    return dict(rows=len(g),known_rows=int(known.sum()),omitted_rows=int(o.sum()),poison_exact_role_rows=poison_exact,gate_spans=gate_span,timings=timings,modes=out)


def compare(cal,held,fits):
    c=cal['modes'];h=held['modes'];ctrl=min(CONTROLS,key=lambda k:(c[k]['mse'],k))
    def g(m):
        a=m['local'];b=m[ctrl]
        return dict(relative_mse_gain=(b['mse']-a['mse'])/b['mse'],actors_improved=sum(a['per_actor'][k]<b['per_actor'][k]-1e-12 for k in b['per_actor']))
    cg=g(c);hg=g(h);conv=all(f['fit']['local']['final']['converged']for f in fits)
    cp=cg['relative_mse_gain']>=.03 and cg['actors_improved']==2 and conv
    hp=hg['relative_mse_gain']>=.03 and hg['actors_improved']>=2 and conv
    return dict(control=ctrl,cal=cg,held=hg,converged=conv,cal_promotes=cp,held_gate=hp,joint=cp and hp)


def panel(cohort,eligible,seed,omit):
    selected=np.random.default_rng(seed).permutation(eligible)
    f=cohort.subset(np.isin(cohort.actor,selected[:3])&(cohort.activity!=omit));c=cohort.subset(np.isin(cohort.actor,selected[3:5])&(cohort.activity!=omit));h=cohort.subset(np.isin(cohort.actor,selected[5:]))
    start=time.perf_counter();r=[role_fits(f,j,seed)for j in range(3)];fit_ms=(time.perf_counter()-start)*1e3
    cal=errors_for(c,r,omit);held=errors_for(h,r,omit)
    return dict(seed=seed,omitted_activity=omit,fit_groups=selected[:3].tolist(),cal_groups=selected[3:5].tolist(),held_groups=selected[5:].tolist(),fit_rows=len(f.actor),fit_ms=fit_ms,
         roles=[dict(role=ROLES[j],observed_slots=list(q['role_slots']),gate_fit=q['gate_fit'],fit=q['fit'],
         coefficients={mode:dict(mx=m.mx.tolist(),sx=m.sx.tolist(),my=m.my.tolist(),sy=m.sy.tolist(),maps=[a.tolist()for a in m.maps],b=m.b.tolist(),gate=[m.gate.q,m.gate.h])for mode,m in q['models'].items()})for j,q in enumerate(r)],
         cal=cal,held=held,compare=compare(cal,held,r))


def summary(panels):
    avg=lambda a:float(np.mean([v for v in a if v is not None]))if any(v is not None for v in a)else None
    modes={}
    for k in panels[0]['held']['modes']:
        rr=[p['held']['modes'][k]for p in panels]
        modes[k]={m:avg([x[m]for x in rr])for m in ('mse','known_mse','omitted_mse','raw_mse')}
        modes[k]['per_role_mse']={j:avg([x['per_role_mse'][j]for x in rr])for j in ROLES}
    return dict(panels=len(panels),held_rows=sum(p['held']['rows']for p in panels),held_omitted_rows=sum(p['held']['omitted_rows']for p in panels),cal_poison_exact_role_rows=sum(p['cal']['poison_exact_role_rows']for p in panels),held_poison_exact_role_rows=sum(p['held']['poison_exact_role_rows']for p in panels),
                cal_promotions=sum(p['compare']['cal_promotes']for p in panels),held_gates=sum(p['compare']['held_gate']for p in panels),joint=sum(p['compare']['joint']for p in panels),mean_cal_selected_control_mse=avg([p['held']['modes'][p['compare']['control']]['mse']for p in panels]),modes=modes)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cohorts',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO26_LOCAL_ORIENTATION_RESULTS.json'));ar=parser.parse_args()
    c=read_cohorts(ar.cohorts,COHORT_SHA)['pamap2'];eligible,_=eligible_groups(c);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        r=panel(c,eligible,seed,omit);rows.append(r);print(seed,omit,r['compare'],flush=True)
    obj=dict(scope='Same-domain bounded source-only local orientation for estimated other-role future descriptor, not observed target, native/HKB, causal or physical pose.',pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,eligible_participants=eligible.tolist(),quick=ar.quick,panels=rows,summary=summary(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
