"""GEO30 full precision FPE source-side relation geometry, target HELD only."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_external_role_geometry import COHORT_SHA,eligible_groups,ROLES
from .external_role_geometry import PAMAP2_SHA,read_cohorts
from .benchmark_cross_view_residual_metric import (source_poison,source_role_fit,accuracy,eval_margin)
from .cross_view_residual_metric import (source_scale,triplets,deltas,other_teacher)
from .adaptive_fpe_spectral import (BANDWIDTHS,DIMS,bank,fit_adaptive,metric,feature,finite_distance)

PANELS=tuple(zip((300901,300907,300913,300921,300927,300933),(2,4,6,13,16,24)))
FLATS=('euclidean','diagonal','full_psd','learned_rank1','whitened')
SPECS=('random_fpe','halton_fpe','harmonic_fpe','bandwidth_only','adaptive_fpe','exact_gaussian','adaptive_exact_reference','random_exact_reference')
CONTROL=tuple(k for k in FLATS+SPECS if k not in ('adaptive_fpe','adaptive_exact_reference','random_exact_reference'))


def fit_spectral_role(fit,sc,fa,fb,fg,ca,cb,cg,role,seed,dims):
    n,f,ok=other_teacher(fa,fb,role);cn,cf,co=other_teacher(ca,cb,role)
    if len(np.unique(fg[ok]))<2 or len(np.unique(cg[co]))!=2:raise ValueError("actual source teacher support")
    aa=fa[:,role,:];bb=fb[:,role,:];m=dims//2
    bases={k:bank(k,m,seed)for k in ('random','halton','harmonic')}
    out={};records={}
    def one(name,candidates,start):
        val,h0,mode,status=max(candidates,key=lambda r:(r[0],-r[1]))
        out[name]=mode
        records[name]=dict(chosen_h0=h0,h=mode.h,v=mode.v.tolist(),fit=status,all_cal=[dict(accuracy=a,base_h=b,h=c.h,status=s)for a,b,c,s in candidates],
             cal=eval_margin(mode.distance(cf)-mode.distance(cn),cg[co]),prepared_bytes=mode.prepared_nbytes+sc[role].nbytes,research_bytes=mode.research_state_nbytes+sc[role].nbytes,bank_bytes=mode.coeff.nbytes,real_dims=mode.real_dims,norm=mode.norm,coefficients=mode.coeff.tolist(),fit_cal_ms=(time.perf_counter()-start)*1e3)
    for name in ('random_fpe','halton_fpe','harmonic_fpe','exact_gaussian','bandwidth_only','adaptive_fpe'):
        start=time.perf_counter();choices=[]
        for h0 in BANDWIDTHS:
            v=np.zeros(6);h=h0;st=dict(converged=True)
            if name in ('adaptive_fpe','bandwidth_only'):
                v,h,st=fit_adaptive(n,f,fg[ok],bases['random'],h0,seed,name=='adaptive_fpe')
            kind='gaussian'if name=='exact_gaussian'else'finite'
            bname=name.split('_')[0]if name in ('random_fpe','halton_fpe','harmonic_fpe')else'random'
            a=metric(bases[bname],v,h,kind,aa,bb,fg)
            choices.append((accuracy(a.distance(cf)-a.distance(cn),cg[co]),h0,a,st))
        one(name,choices,start)
    for ref,finite in (('adaptive_exact_reference','adaptive_fpe'),('random_exact_reference','random_fpe')):
        x=out[finite];z=metric(np.empty((0,6)),x.v,x.h,'gaussian',aa,bb,fg);out[ref]=z
        records[ref]=dict(chosen_h0=records[finite]['chosen_h0'],h=x.h,v=x.v.tolist(),fit=dict(converged=records[finite]['fit']['converged']),all_cal=[],
             cal=eval_margin(z.distance(cf)-z.distance(cn),cg[co]),prepared_bytes=z.prepared_nbytes+sc[role].nbytes,research_bytes=z.research_state_nbytes+sc[role].nbytes,bank_bytes=0,real_dims=0,norm=z.norm,coefficients=[],fit_cal_ms=0.)
    return out,records


def fit_context(fit,cal,seed,model_seed):
    sc=source_scale(fit);tf,fg=triplets(fit,128,seed+7);tc,cg=triplets(cal,128,seed+17)
    fa,fb=deltas(fit,tf,sc);ca,cb=deltas(cal,tc,sc);flats=[];flat_records=[];dims={}
    for role in (0,1):
        m,r=source_role_fit(fit,cal,fa,fb,fg,ca,cb,cg,sc,role,model_seed+role*7919);flats.append(m);flat_records.append(r)
    for n in DIMS:
        models=[];records=[]
        for role in (0,1):
            m,r=fit_spectral_role(fit,sc,fa,fb,fg,ca,cb,cg,role,model_seed+role*7919,n);models.append(m);records.append(r)
        dims[str(n)]=dict(models=models,records=records)
    return dict(scales=sc,fit_digest=fit.digest,cal_digest=cal.digest,fit_triples=tf,cal_triples=tc,flat_models=flats,flat_records=flat_records,dims=dims)


def parity(m,view,T,role,scales,d1,d2):
    # Actual finite real-coordinate feature vector at each observed source
    # window; compare direct sin² pair kernel vs squared coordinate difference.
    x=view.values[:,role,:]/scales[role]
    start=time.perf_counter();phi=feature(x,m.coeff);transform_ms=(time.perf_counter()-start)*1e3
    a,b,c=T.T;start=time.perf_counter();f1=np.sum((phi[b]-phi[a])**2,1)/m.norm;f2=np.sum((phi[c]-phi[a])**2,1)/m.norm
    pair_ms=(time.perf_counter()-start)*1e3
    er=float(max(np.max(abs(f1-d1)),np.max(abs(f2-d2))))
    ne=float(np.max(abs(np.sum(phi*phi,1)-1)))
    if er>2e-10 or ne>2e-13:raise AssertionError("finite FPE exact feature identity")
    return dict(max_distance_error=er,max_unit_norm_error=ne,source_windows=len(x),real_dims=phi.shape[1],feature_cache_bytes=phi.nbytes,feature_transform_ms=transform_ms,feature_pair_ms=pair_ms)


def held_context(held,target_future,fits,seed,omitted):
    T,g=triplets(held,256,seed+27);a,b=deltas(held,T,fits['scales'])
    q,p,r=T.T;y=np.asarray(target_future,float);d1=np.sum((y[p]-y[q])**2,1);d2=np.sum((y[r]-y[q])**2,1)
    valid=abs(d1-d2)>.05*(d1+d2);sgn=np.where(d2>d1,1.,-1.)
    def eval_modes(models,names):
        out={}
        cache={}
        for name in names:
            src=[];pairs=[];par=[];start=time.perf_counter()
            for role in (0,1):
                m=models[role][name];aa=m.distance(a[:,role]);bb=m.distance(b[:,role]);pairs.append((aa,bb))
            ms=(time.perf_counter()-start)*1e3
            for role in (0,1):
                m=models[role][name];n,f,k=other_teacher(a,b,role)
                src.append(eval_margin(m.distance(f)-m.distance(n),g[k]))
                if getattr(m,'kind',None)=='finite':par.append(parity(m,held,T,role,fits['scales'],*pairs[role]))
            D1=pairs[0][0]+pairs[1][0];D2=pairs[0][1]+pairs[1][1];margin=(D2-D1)*sgn
            result=eval_margin(margin[valid],g[valid]);result.update(
                known_accuracy=accuracy(margin,g,valid&(held.activities[q]!=omitted)),
                omitted_accuracy=accuracy(margin,g,valid&(held.activities[q]==omitted)))
            out[name]=dict(target=result,source_held=src,pair_read_ms=ms,feature_parity=par)
            cache[name]=pairs
        for finite,ref in (('adaptive_fpe','adaptive_exact_reference'),('random_fpe','random_exact_reference')):
            if finite not in cache:continue
            errors=[]
            for role in (0,1):
                fm=models[role][finite];rm=models[role][ref]
                # Compare raw unnormalized finite kernel vs exact continuous
                # reference at the SAME spectral orientation/bandwidth.
                x=cache[finite][role];y=cache[ref][role]
                diff=np.r_[x[0]*fm.norm-y[0]*rm.norm,x[1]*fm.norm-y[1]*rm.norm]
                errors.append(dict(rmse=float(np.sqrt(np.mean(diff*diff))),mae=float(np.mean(abs(diff))),max_abs=float(np.max(abs(diff)))))
            out[finite]['continuous_reference_distance_error']=errors
        return out
    flat=eval_modes(fits['flat_models'],FLATS)
    dims={str(n):eval_modes(fits['dims'][str(n)]['models'],SPECS)for n in DIMS}
    return dict(held_view_digest=held.digest,teacher_count=int(valid.sum()),omitted_teacher_count=int(np.sum(valid&(held.activities[q]==omitted))),all_target_triplets=len(T),triples=T.tolist(),flat=flat,dims=dims)


def aggregate_cal(contexts,mode,n):
    if mode in FLATS:rr=[r['modes'][mode]['cal']for c in contexts for r in c['flat_records']]
    else:rr=[r[mode]['cal']for c in contexts for r in c['spectral_records'][str(n)]]
    return aggregate_rows(rr)


def aggregate_rows(rows):
    avg=lambda k:float(np.mean([r[k]for r in rows if r.get(k)is not None]))if any(r.get(k)is not None for r in rows)else None
    actors=sorted(set(a for r in rows for a in r['per_actor']))
    return dict(accuracy=avg('accuracy'),known_accuracy=avg('known_accuracy'),omitted_accuracy=avg('omitted_accuracy'),per_actor={a:float(np.mean([r['per_actor'][a]for r in rows if a in r['per_actor']]))for a in actors})


def aggregate_held(contexts,mode,n,part):
    r=[]
    for c in contexts:
        x=c['held']['flat'][mode]if mode in FLATS else c['held']['dims'][str(n)][mode]
        r.extend(x['source_held']if part=='source_held'else[x['target']])
    return aggregate_rows(r)


def gate(modes,contexts,n):
    ctrl=max(CONTROL,key=lambda k:(modes[k]['cal']['accuracy'],k))
    def g(part):
        a=modes['adaptive_fpe'][part];b=modes[ctrl][part]
        return dict(gain=a['accuracy']-b['accuracy'],actors_improved=sum(a['per_actor'][x]>b['per_actor'][x]+1e-12 for x in b['per_actor']))
    cg=g('cal');hg=g('target')
    conv=all(r['adaptive_fpe']['fit']['converged']for c in contexts for r in c['spectral_records'][str(n)])
    cp=cg['gain']>=.03 and cg['actors_improved']==2 and conv;hp=hg['gain']>=.03 and hg['actors_improved']>=2 and conv
    return dict(control=ctrl,cal=cg,held=hg,converged=conv,cal_promotes=cp,held_gate=hp,joint=cp and hp)


def panel(cohort,eligible,seed,omit):
    selected=np.random.default_rng(seed).permutation(eligible)
    fm=np.isin(cohort.actor,selected[:3])&(cohort.activity!=omit);cm=np.isin(cohort.actor,selected[3:5])&(cohort.activity!=omit);hm=np.isin(cohort.actor,selected[5:])
    def source(mask,target):return source_poison(cohort.current[mask],cohort.actor[mask],cohort.activity[mask],cohort.start[mask],target)
    start=time.perf_counter();contexts=[];fit_objs=[]
    for target in range(3):
        fv=source(fm,target);cv=source(cm,target);hv=source(hm,target)
        f=fit_context(fv,cv,seed,seed+target*10007);fit_objs.append((hv,f))
        contexts.append(dict(target=ROLES[target],observed_slots=list(fv.roles),fit_digest=f['fit_digest'],cal_digest=f['cal_digest'],scales=f['scales'].tolist(),fit_triples=f['fit_triples'].tolist(),cal_triples=f['cal_triples'].tolist(),flat_records=f['flat_records'],spectral_records={n:v['records']for n,v in f['dims'].items()},poison_fit_cal_source_rows=len(fv.actors)+len(cv.actors),poison_held_source_rows=len(hv.actors)))
    fit_ms=(time.perf_counter()-start)*1e3
    choices={str(n):{mode:{'cal':aggregate_cal(contexts,mode,n)}for mode in FLATS+SPECS}for n in DIMS}
    # Independent CAL source teacher selection frozen before target future.
    control={n:max(CONTROL,key=lambda k:(v[k]['cal']['accuracy'],k))for n,v in choices.items()}
    for target,(hv,f)in enumerate(fit_objs):contexts[target]['held']=held_context(hv,cohort.future[hm,target,:],f,seed,omit)
    if any(c['fit_triples']!=contexts[0]['fit_triples']or c['cal_triples']!=contexts[0]['cal_triples']or c['held']['triples']!=contexts[0]['held']['triples']for c in contexts[1:]):raise AssertionError("same source/held relation inventory")
    for n in DIMS:
        for mode in FLATS+SPECS:
            for part in ('source_held','target'):choices[str(n)][mode][part]=aggregate_held(contexts,mode,n,part)
    gates={str(n):gate(choices[str(n)],contexts,n)for n in DIMS}
    if any(gates[n]['control']!=v for n,v in control.items()):raise AssertionError("held target changed source-only choice")
    return dict(seed=seed,omitted_activity=omit,fit_groups=selected[:3].tolist(),cal_groups=selected[3:5].tolist(),held_groups=selected[5:].tolist(),fit_rows=int(fm.sum()),cal_rows=int(cm.sum()),held_rows=int(hm.sum()),fit_cal_ms=fit_ms,contexts=contexts,modes=choices,gates=gates)


def summary(panels):
    avg=lambda vals:float(np.mean([v for v in vals if v is not None]))if any(v is not None for v in vals)else None
    dims={}
    for n in DIMS:
        ns=str(n);modes={}
        for mode in FLATS+SPECS:
            modes[mode]={part:{k:avg([p['modes'][ns][mode][part][k]for p in panels])for k in ('accuracy','known_accuracy','omitted_accuracy')}for part in ('cal','source_held','target')}
        gg=[p['gates'][ns]for p in panels]
        dims[ns]=dict(modes=modes,cal_promotes=sum(v['cal_promotes']for v in gg),held_gates=sum(v['held_gate']for v in gg),joint=sum(v['joint']for v in gg),controls=[v['control']for v in gg],selected_control_target_accuracy=avg([p['modes'][ns][v['control']]['target']['accuracy']for p,v in zip(panels,gg)]))
    return dict(panels=len(panels),held_rows=sum(p['held_rows']for p in panels),held_target_teachers=sum(t['held']['teacher_count']for p in panels for t in p['contexts']),held_target_omitted_teachers=sum(t['held']['omitted_teacher_count']for p in panels for t in p['contexts']),poison_fit_cal_source_rows=sum(t['poison_fit_cal_source_rows']for p in panels for t in p['contexts']),poison_held_source_rows=sum(t['poison_held_source_rows']for p in panels for t in p['contexts']),dimensions=dims)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cohorts',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--resume',type=Path);parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO30_ADAPTIVE_FPE_RESULTS.json'));ar=parser.parse_args()
    c=read_cohorts(ar.cohorts,COHORT_SHA)['pamap2'];eligible,_=eligible_groups(c);rows=[];selected=PANELS[:1]if ar.quick else PANELS
    if ar.resume:
        prior=json.loads(ar.resume.read_text())
        if prior['cohort_descriptor_sha256']!=COHORT_SHA or prior['pamap2_archive_sha256']!=PAMAP2_SHA:raise ValueError('foreign resume inventory')
        rows=prior['panels']
        if [(p['seed'],p['omitted_activity'])for p in rows]!=list(selected[:len(rows)]) or len(rows)>len(selected):raise ValueError('resume panel sequence')
    for seed,omit in selected[len(rows):]:
        p=panel(c,eligible,seed,omit);rows.append(p)
        obj=dict(scope='Source-only spectral relation teacher, held missing role future observed only in evaluation, full precision finite kernel not quantization/fact/native/HKB or clinical/causal claim.',pamap2_archive_sha256=PAMAP2_SHA,cohort_descriptor_sha256=COHORT_SHA,quick=ar.quick,complete=len(rows)==len(selected),panels=rows,summary=summary(rows))
        tmp=ar.output.with_name(ar.output.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(ar.output)
        print(seed,omit,p['gates'],flush=True)

if __name__=='__main__':main()
