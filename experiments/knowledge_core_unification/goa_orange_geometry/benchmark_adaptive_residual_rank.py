"""GEO20 nested source-only residual rank selection, CAL not used for choice."""
from __future__ import annotations
import argparse,json,math,time
from pathlib import Path
import numpy as np
from .benchmark_predictive_geometry import (SOURCE_SHA,INNER_SHA,EXTRACT_SHA,load,fit_cross,predict)
from .benchmark_lowrank_uncertainty import one_view
from .predictive_geometry_uncertainty import fit_shape
from .lowrank_predictive_covariance import residual_covariance,factor_em

PANELS=tuple(zip((200901,200907,200913,200921,200927,200933),'DIJMOR'))
MODES=('global_sphere','global_diag','global_block3','global_full','factor1','factor2')
FULL_TOL=.05
BLOCK_TOL=.01


def fold_scores(x,y,g):
    """Every outer validation actor absent even from inner point selection."""
    records=[]
    for actor in np.unique(g):
        v=g==actor;t=~v
        xfit,yfit,gfit=x[t],y[t],g[t]
        model,ridge,oof,inner_scores=fit_cross(xfit,yfit,gfit)
        sy=model[3];rf=(yfit-oof)/sy;rv=(y[v]-predict(model,x[v]))/sy
        C=residual_covariance(rf,gfit);scores={};status={}
        for mode in MODES:
            if mode.startswith('global'):
                shape=fit_shape(mode,xfit,rf,gfit)
                s,ld,_=shape.statistics(x[v],rv)
                scores[mode]=float(.5*np.mean(s*s+ld)/rv.shape[1])
            else:
                k=int(mode[-1]);shape,st=factor_em(C,k)
                p=shape.prepare();s=p.scores(rv)
                scores[mode]=float(.5*(np.mean(s*s)+p.logdet)/rv.shape[1]);status[mode]=st
        records.append(dict(valid_actor=int(actor),inner_fit_groups=np.unique(gfit).tolist(),ridge=ridge,inner_point_choices=inner_scores,valid_rows=int(v.sum()),nll=scores,fit_status=status))
    return records


def choose(records,cap):
    if cap not in (192,288):raise ValueError("fixed budget")
    means={m:float(np.mean([r['nll'][m] for r in records])) for m in MODES}
    admissible=[]
    fits={}
    for m,cost in (('factor1',192),('factor2',288)):
        ok=all(r['fit_status'][m]['converged'] for r in records)
        fits[m]=dict(all_folds_converged=ok,converged_folds=sum(r['fit_status'][m]['converged'] for r in records),
                     delta_full=means[m]-means['global_full'],delta_block=means[m]-means['global_block3'])
        if cost<=cap and ok and means[m]<=means['global_full']+FULL_TOL and means[m]<=means['global_block3']+BLOCK_TOL:
            admissible.append(m)
    audit=min((m for m,cost in (('factor1',192),('factor2',288))if cost<=cap),key=lambda m:means[m])
    return dict(cap_bytes=cap,selected=admissible[0]if admissible else None,best_fit_unqualified_audit=audit,mean_nll=means,fit_details=fits)


def panel(a,acts,ds,seed,omit,src):
    people=np.random.default_rng(seed).permutation(np.unique(a))
    fit=np.isin(a,people[:19])&(acts!=omit)
    tg='watch'if src=='phone'else'phone'
    start=time.perf_counter();records=fold_scores(ds[src+'_invariant'][fit],ds[tg+'_invariant'][fit],a[fit]);selection_ms=(time.perf_counter()-start)*1e3
    if len(records)!=19:raise ValueError("outer FIT group inventory")
    choice=[choose(records,cap)for cap in (192,288)]
    # Only now read/calibrate HELD/CAL in one_view, using pre-established choice.
    row=one_view(a,acts,ds,seed,omit,src)
    for c in choice:
        selected=c['selected'];r=None
        if selected and row['modes'][selected]['fit']['converged']:
            r=row['modes'][selected];c['final_qualified']=True
        else:c['final_qualified']=False
        if not r:
            c['held']=None;c['held_noninferior_gate']=False
            continue
        fixed=row['modes']['factor2'];c['held']=dict(selected=selected,numeric_bytes=r['numeric_bytes'],known_groups=r['held']['known_group'],known_rows=r['held']['known_row'],omitted_rows=r['held']['omitted_row'],all_groups=r['held']['all_group'],log_volume=r['log_volume'],omitted_excess=r['omitted_excess'],q=r['q'])
        gd=r['held']['known_group'][0]-fixed['held']['known_group'][0]
        rd=r['held']['known_row']-fixed['held']['known_row']
        vd=r['log_volume']-fixed['log_volume']
        c['held_tradeoff']=dict(group_delta=gd,row_delta=rd,log_volume_delta=vd)
        c['held_noninferior_gate']=gd>=-1 and rd>=-.02 and vd<=math.log(1.1)
    row['nested_fit_selection_ms']=selection_ms;row['nested_fit_folds']=records;row['policy']=choice
    return row


def summary(panels):
    res={}
    for i,cap in enumerate((192,288)):
        cs=[p['policy'][i]for p in panels];q=[v for v in cs if v['final_qualified']]
        ident={m:sum(v['held']['selected']==m for v in q) for m in ('factor1','factor2')}
        coverage=sum(v['held_noninferior_gate']for v in cs)
        mb=float(np.mean([v['held']['numeric_bytes']for v in q])) if q else None
        res[str(cap)]=dict(qualified=len(q),refused=len(cs)-len(q),selected=ident,noninferior_all_panels=coverage,qualified_mean_bytes=mb,
           research_pass=len(q)>=10 and coverage>=10 and mb is not None and mb<=.9*288,
           qualified_known_groups=sum(v['held']['known_groups'][0]for v in q),qualified_possible_groups=sum(v['held']['known_groups'][1]for v in q),
           qualified_log_volume_mean=float(np.mean([v['held']['log_volume']for v in q])) if q else None)
    return dict(panels=len(panels),held_rows=sum(p['held_rows']for p in panels),held_omitted_rows=sum(p['held_omitted_rows']for p in panels),mean_nested_fit_selection_ms=float(np.mean([p['nested_fit_selection_ms']for p in panels])),
                policy=res,fixed={mode:dict(mean_log_volume=float(np.mean([p['modes'][mode]['log_volume']for p in panels])),known_groups=sum(p['modes'][mode]['held']['known_group'][0]for p in panels),known_row=float(np.mean([p['modes'][mode]['held']['known_row']for p in panels])),omitted_row=float(np.mean([p['modes'][mode]['held']['omitted_row']for p in panels])),numeric_bytes=panels[0]['modes'][mode]['numeric_bytes'])for mode in ('global_block3','global_full','factor1','factor2')})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--descriptors',required=True,type=Path);parser.add_argument('--quick',action='store_true');parser.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO20_ADAPTIVE_RANK_RESULTS.json'));ar=parser.parse_args()
    a,acts,ds=load(ar.descriptors);rows=[]
    for seed,omit in (PANELS[:1]if ar.quick else PANELS):
        for src in ('phone','watch'):
            r=panel(a,acts,ds,seed,omit,src);rows.append(r);print(seed,omit,src,[(c['cap_bytes'],c['selected'],c['held_noninferior_gate'])for c in r['policy']],flush=True)
    obj=dict(scope='FIT-only rank admission for an inferred target geometry under a declared retained uncertainty shape budget, CAL whole-group known support only, no fact authority.',source_sha256=SOURCE_SHA,inner_sha256=INNER_SHA,extractor_sha256=EXTRACT_SHA,quick=ar.quick,panels=rows,summary=summary(rows))
    ar.output.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
