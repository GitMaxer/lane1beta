"""GEO28 source-only confidence selection and exact coverage held evaluator."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import COHORT_SHA,eligible_groups,ROLES
from .external_role_geometry import PAMAP2_SHA,read_cohorts
from .benchmark_cross_view_residual_metric import fit_context,source_poison
from .cross_view_residual_metric import MODES,triplets,deltas
from .selective_rank_confidence import margin,agreement_confidence,exact_mask,fit_cut,risk

PANELS=tuple(zip((280901,280907,280913,280921,280927,280933),(2,3,7,13,16,17)))
COVERAGES=(.1,.25,.5,.7,.9)
RANDOM_REPS=8
POLICIES=('agreement','agreement_only','selected_margin','max_source_margin','min_source_margin','euclidean_agreement','strong_margin_CAL')+tuple(m+'_margin'for m in MODES)+('random',)


def context_scores(view,fits,T,g):
    a,b=deltas(view,T,fits['scales'])
    raw=(margin(np.sum(a[:,0]**2,1),np.sum(b[:,0]**2,1)),margin(np.sum(a[:,1]**2,1),np.sum(b[:,1]**2,1)))
    out={}
    for mode in MODES:
        da=[fits['models'][j][mode].distance(a[:,j])for j in (0,1)]
        db=[fits['models'][j][mode].distance(b[:,j])for j in (0,1)]
        out[mode]=dict(role=[margin(da[j],db[j])for j in (0,1)],combined=margin(da[0]+da[1],db[0]+db[1]))
    return dict(raw=raw,models=out,groups=g)


def source_predictor_choice(contexts,cal_scores):
    # Source-only unselective accuracy from existing GEO27 fitted teachers.
    vals={mode:float(np.mean([r['modes'][mode]['cal']['accuracy']for f in contexts for r in f['fit_records']]))for mode in MODES}
    primary=max(MODES,key=lambda m:(vals[m],m))
    # Strongest source margin on CAL cross-view selective proxy (directional).
    errors={}
    for mode in MODES:
        rr=[]
        for c in cal_scores:
            for j in (0,1):
                pred=c['models'][mode]['role'][j];other=c['raw'][1-j]
                mask=exact_mask(abs(pred),c['groups'],.5)
                rr.append(risk(pred,np.sign(other),abs(other)>.05,mask,c['groups'])['conservative_risk'])
        errors[mode]=float(np.mean(rr))
    strong=min(MODES,key=lambda m:(errors[m],m))
    return primary,strong,vals,errors


def policy_scores(scores,selected,strong,seed):
    a,b=scores['raw'];conf,agree,_=agreement_confidence(a,b)
    combined=scores['models'][selected]['combined']
    out={'agreement':(combined,conf),'agreement_only':(combined,agree.astype(float)),
         'selected_margin':(combined,abs(combined)),'max_source_margin':(combined,np.maximum(abs(a),abs(b))),
         'min_source_margin':(combined,np.minimum(abs(a),abs(b))),
         'euclidean_agreement':(scores['models']['euclidean']['combined'],conf),
         'strong_margin_CAL':(scores['models'][strong]['combined'],abs(scores['models'][strong]['combined']))}
    for mode in MODES:
        p=scores['models'][mode]['combined'];out[mode+'_margin']=(p,abs(p))
    for j in range(RANDOM_REPS):out['random_'+str(j)]=(combined,np.random.default_rng(seed+1009*(j+1)).random(len(combined)))
    return out


def mask_digest(a):
    return hashlib.sha256(np.packbits(np.asarray(a,bool),bitorder='little').tobytes()+str(len(a)).encode()).hexdigest()


def plans(cal,held,selected,strong,seed):
    c=policy_scores(cal,selected,strong,seed+7);h=policy_scores(held,selected,strong,seed+17)
    cal_ties=np.random.default_rng(seed+121).random(len(cal['groups']));held_ties=np.random.default_rng(seed+191).random(len(held['groups']))
    out={}
    for name in c:
        _,cs=c[name];p,hs=h[name];rows={}
        for cov in COVERAGES:
            st=time.perf_counter();mask=exact_mask(hs,held['groups'],cov);cut=fit_cut(cs,cal_ties,cov);fixed=cut.apply(hs,held_ties)
            rows[str(cov)]=dict(exact=mask,threshold=fixed,cal_cut=dict(score=cut.score,tie=cut.tie,cal_count=cut.cal_count,cal_rows=cut.cal_rows),planning_ms=(time.perf_counter()-st)*1e3)
        out[name]=dict(pred=p,rows=rows)
    # Exact same allocation per actor across every source-only policy.
    for cov in COVERAGES:
        masks=[r['rows'][str(cov)]['exact']for r in out.values()]
        first=[int(np.sum(masks[0]&(held['groups']==a)))for a in np.unique(held['groups'])]
        if any([int(np.sum(m&(held['groups']==a)))for a in np.unique(held['groups'])]!=first for m in masks):raise AssertionError("equal query budget violated")
    return out


def avg_random(records):
    out={}
    scalar=('rows','accepted','accepted_definite','accepted_unsupported','coverage','conservative_risk','definite_risk','actor_groups_with_acceptance','actor_risk_min','actor_risk_max')
    for k in scalar:
        vals=[r[k]for r in records if r[k]is not None];out[k]=float(np.mean(vals))if vals else None
    for k in ('per_actor','per_definite_actor'):
        keys=sorted(set(a for r in records for a in r[k]))
        out[k]={a:float(np.mean([r[k][a]for r in records if a in r[k]]))for a in keys}
    out['replicate_risk']=[r['conservative_risk']for r in records]
    return out


def evaluate(plans_,held_scores,T,target,query_activities,omitted):
    q,p,r=T.T;y=np.asarray(target,float)
    da=np.sum((y[p]-y[q])**2,1);db=np.sum((y[r]-y[q])**2,1);tm=margin(da,db)
    valid=abs(tm)>.05;teacher=np.sign(tm);g=held_scores['groups'];om=np.asarray(query_activities)==omitted
    def restricted(pred,mask):
        return risk(pred[om],teacher[om],valid[om],mask[om],g[om]) if om.any() else dict(rows=0,accepted=0,accepted_definite=0,accepted_unsupported=0,coverage=None,conservative_risk=None,definite_risk=None,per_actor={},per_definite_actor={},actor_groups_with_acceptance=0,actor_risk_min=None,actor_risk_max=None)
    out={}
    for name,plan in plans_.items():
        rr={}
        for cov,data in plan['rows'].items():
            exact=risk(plan['pred'],teacher,valid,data['exact'],g);fixed=risk(plan['pred'],teacher,valid,data['threshold'],g)
            rr[cov]=dict(exact=exact,threshold=fixed,omitted_exact=restricted(plan['pred'],data['exact']),omitted_threshold=restricted(plan['pred'],data['threshold']),cal_cut=data['cal_cut'],exact_mask_sha256=mask_digest(data['exact']),threshold_mask_sha256=mask_digest(data['threshold']),planning_ms=data['planning_ms'])
        out[name]=rr
    # Fixed-seed random policies, do not cherry-pick replica.
    random={}
    for cov in COVERAGES:
        k=str(cov);rr=[out['random_'+str(j)][k]for j in range(RANDOM_REPS)]
        random[k]=dict(exact=avg_random([v['exact']for v in rr]),threshold=avg_random([v['threshold']for v in rr]),omitted_exact=avg_random([v['omitted_exact']for v in rr]),omitted_threshold=avg_random([v['omitted_threshold']for v in rr]),replicate_cuts=[v['cal_cut']for v in rr],replicate_exact_mask_sha256=[v['exact_mask_sha256']for v in rr],replicate_threshold_mask_sha256=[v['threshold_mask_sha256']for v in rr],planning_ms=float(np.mean([v['planning_ms']for v in rr])))
    for j in range(RANDOM_REPS):out.pop('random_'+str(j))
    out['random']=random
    return dict(target_teacher_supported=int(valid.sum()),target_teacher_unsupported=int((~valid).sum()),omitted_query_rows=int(om.sum()),omitted_teacher_supported=int(np.sum(om&valid)),rows=len(g),policies=out,
                unselective=risk(plans_['agreement']['pred'],teacher,valid,np.ones(len(g),bool),g))


def aggregate_context(rr,mode,cov,policy):
    rows=[r['observed']['policies'][mode][cov][policy]for r in rr];om=[r['observed']['policies'][mode][cov]['omitted_'+policy]for r in rr]
    avg=lambda k:float(np.mean([v[k]for v in rows if v[k]is not None]))if any(v[k]is not None for v in rows)else None
    a=sorted(set(k for v in rows for k in v['per_actor']));p={k:float(np.mean([v['per_actor'][k]for v in rows if k in v['per_actor']]))for k in a}
    return dict(rows=sum(v['rows']for v in rows),accepted=sum(v['accepted']for v in rows),accepted_definite=sum(v['accepted_definite']for v in rows),accepted_unsupported=sum(v['accepted_unsupported']for v in rows),
                omitted_rows=sum(v['rows']for v in om),omitted_accepted=sum(v['accepted']for v in om),omitted_risk=float(np.mean([v['conservative_risk']for v in om if v['conservative_risk']is not None]))if any(v['conservative_risk']is not None for v in om)else None,coverage=avg('coverage'),conservative_risk=avg('conservative_risk'),definite_risk=avg('definite_risk'),per_actor=p,actor_risk_min=min(p.values())if p else None,actor_risk_max=max(p.values())if p else None)


def panel(cohort,eligible,seed,omit):
    selected=np.random.default_rng(seed).permutation(eligible)
    fm=np.isin(cohort.actor,selected[:3])&(cohort.activity!=omit);cm=np.isin(cohort.actor,selected[3:5])&(cohort.activity!=omit);hm=np.isin(cohort.actor,selected[5:])
    def source(mask,target):return source_poison(cohort.current[mask],cohort.actor[mask],cohort.activity[mask],cohort.start[mask],target)
    start=time.perf_counter();fits=[];scores_cal=[];scores_held=[];held_T=[];contexts=[]
    for target in range(3):
        fv=source(fm,target);cv=source(cm,target);hv=source(hm,target)
        f=fit_context(fv,cv,seed,seed+target*10007);fits.append(f)
        tc,gc=triplets(cv,128,seed+17);th,gh=triplets(hv,256,seed+27)
        np.testing.assert_array_equal(tc,f['cal_triples'])
        scores_cal.append(context_scores(cv,f,tc,gc));scores_held.append(context_scores(hv,f,th,gh));held_T.append(th)
        contexts.append(dict(target=ROLES[target],fit_digest=f['fit_digest'],cal_digest=f['cal_digest'],held_source_digest=hv.digest,fit_teacher_records=f['fit_records'],held_triplets=th.tolist(),fit_cal_poison_rows=len(fv.actors)+len(cv.actors),held_poison_rows=len(hv.actors)))
    if any(not np.array_equal(t,held_T[0])for t in held_T[1:]):raise AssertionError("matched context teacher inventory")
    primary,strong,source_acc,source_risk=source_predictor_choice(fits,scores_cal)
    allplans=[plans(c,h,primary,strong,seed+j*7919)for j,(c,h)in enumerate(zip(scores_cal,scores_held))]
    source_fit_plan_ms=(time.perf_counter()-start)*1e3
    # All accepted masks, priorities, source-only predictions, model choice and
    # confidence thresholds completed before actual missing-role future access.
    for j in range(3):contexts[j]['observed']=evaluate(allplans[j],scores_held[j],held_T[j],cohort.future[hm,j,:],cohort.activity[hm][held_T[j][:,0]],omit)
    summary={}
    for cov in COVERAGES:
        bb=str(cov);summary[bb]={mode:{kind:aggregate_context(contexts,mode,bb,kind)for kind in ('exact','threshold')}for mode in POLICIES}
    a=summary['0.5']['agreement']['exact'];b=summary['0.5']['strong_margin_CAL']['exact']
    improvement=b['conservative_risk']-a['conservative_risk'];actors=sum(a['per_actor'][g]<b['per_actor'][g]-1e-12 for g in b['per_actor'])
    return dict(seed=seed,omitted_activity=omit,fit_groups=selected[:3].tolist(),cal_groups=selected[3:5].tolist(),held_groups=selected[5:].tolist(),selected_predictor=primary,strongest_CAL_margin_predictor=strong,CAL_source_unselective_accuracy=source_acc,CAL_directional_selective_risk=source_risk,source_fit_plan_ms=source_fit_plan_ms,
                contexts=contexts,coverage_results=summary,primary_gate=dict(absolute_risk_gain=improvement,held_actors_improved=actors,passes=improvement>=.03 and actors>=2))


def summarize(panels):
    avg=lambda a:float(np.mean([v for v in a if v is not None]))if any(v is not None for v in a)else None
    out={}
    for cov in COVERAGES:
        bb=str(cov);out[bb]={}
        for mode in POLICIES:
            out[bb][mode]={}
            for kind in ('exact','threshold'):
                r=[p['coverage_results'][bb][mode][kind]for p in panels]
                a=sorted(set(g for v in r for g in v['per_actor']))
                actor_mean={g:avg([v['per_actor'][g]for v in r if g in v['per_actor']])for g in a}
                out[bb][mode][kind]=dict(accepted=sum(v['accepted']for v in r),accepted_definite=sum(v['accepted_definite']for v in r),accepted_unsupported=sum(v['accepted_unsupported']for v in r),omitted_rows=sum(v['omitted_rows']for v in r),omitted_accepted=sum(v['omitted_accepted']for v in r),omitted_risk=avg([v['omitted_risk']for v in r]),coverage=avg([v['coverage']for v in r]),conservative_risk=avg([v['conservative_risk']for v in r]),definite_risk=avg([v['definite_risk']for v in r]),
                     actor_mean_risk=actor_mean,actor_mean_min=min(actor_mean.values())if actor_mean else None,actor_mean_max=max(actor_mean.values())if actor_mean else None,panel_risks=[v['conservative_risk']for v in r])
    return dict(panels=len(panels),held_triplet_context_rows=sum(c['observed']['rows']for p in panels for c in p['contexts']),held_target_supported=sum(c['observed']['target_teacher_supported']for p in panels for c in p['contexts']),held_target_unsupported=sum(c['observed']['target_teacher_unsupported']for p in panels for c in p['contexts']),
      poison_fit_cal_source_rows=sum(c['fit_cal_poison_rows']for p in panels for c in p['contexts']),poison_held_source_rows=sum(c['held_poison_rows']for p in panels for c in p['contexts']),primary_gate_passes=sum(p['primary_gate']['passes']for p in panels),predictors=[p['selected_predictor']for p in panels],margin_predictors=[p['strongest_CAL_margin_predictor']for p in panels],coverage=out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cohorts',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO28_SELECTIVE_CONFIDENCE_RESULTS.json'));ar=parser.parse_args()
    c=read_cohorts(ar.cohorts,COHORT_SHA)['pamap2'];eligible,_=eligible_groups(c);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        r=panel(c,eligible,seed,omit);rows.append(r);print(seed,omit,r['selected_predictor'],r['strongest_CAL_margin_predictor'],r['primary_gate'],flush=True)
    obj=dict(scope='Source-only confidence selection on benign measured acceleration ranking, held missing-role target evaluator only, no target calibration or fact/native/HKB authority.',pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,quick=ar.quick,panels=rows,summary=summarize(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
