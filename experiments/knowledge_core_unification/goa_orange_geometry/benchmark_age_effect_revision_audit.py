"""Frozen GEO36 credit revision counterfactual diagnostics, no retuning.

Sham labels are intentionally mismatched actual measured differences within
endpoint-age strata, not claimed observations or used for any deployed model.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .observed_age_effect_geometry import (ARCHIVE_SHA,XLS_SHA,D,REG,Effects,load_effects,scaler,fit_metric,predict_metric)
from .benchmark_observed_age_effect_geometry import stats

def audit(path,result):
    data,_=load_effects(path);prior=json.loads(result.read_text())
    if prior['archive']!=ARCHIVE_SHA or prior['member']!=XLS_SHA or prior['effects_digest']!=data.digest:raise ValueError('pinned observed source')
    out=[]
    for p in prior['panels']:
        r=p['revision']
        if 'refused'in r:continue
        seed,omit=p['seed'],p['omit'];g=np.random.default_rng(seed).permutation(np.unique(data.bucket));a=int(.6*len(g));b=int(.8*len(g))
        fit=data.subset(np.isin(data.bucket,g[:a])&(data.age!=omit));held=data.subset(np.isin(data.bucket,g[b:]))
        groups=np.random.default_rng(seed+1907).permutation(np.unique(fit.bucket));n=max(2,int(.7*len(groups)))
        bank=fit.subset(np.isin(fit.bucket,groups[:n]));credit=fit.subset(np.isin(fit.bucket,groups[n:]))
        lb=np.unique(credit.bucket[credit.age>28]);u=np.random.default_rng(seed+7411).permutation(lb);new_b=u[len(u)//2:]
        withheld=(credit.age>28)&np.isin(credit.bucket,new_b);initial=credit.subset(~withheld);new=credit.subset(withheld)
        if (bank.digest,initial.digest,new.digest)!=(r['bank_digest'],r['initial_digest'],r['new_digest']):raise AssertionError('exact observed credit inventory replay')
        m,s,ys=scaler(bank);B=(bank.x-m)/s;Q=(held.x-m)/s;long=credit.subset(credit.age>28);L=(long.x-m)/s;oldlong=initial.subset(initial.age>28);I=(oldlong.x-m)/s
        old=np.asarray(r['modes']['hard']['old_coefficients'],float);actual=np.asarray(r['modes']['hard']['updated_coefficients'],float);h=r['modes']['hard']['h']
        newtheta,realfit=fit_metric(B,bank.rate,bank.bucket,L,long,'diag',h,ys,seed,initial=old[D:],reg=REG/2)
        if not np.array_equal(newtheta,actual[D:]):raise AssertionError('exact actual local update replay')
        unchanged,controlfit=fit_metric(B,bank.rate,bank.bucket,I,oldlong,'diag',h,ys,seed,initial=old[D:],reg=REG/2)
        delta=np.array(long.delta,copy=True);newmask=withheld[credit.age>28];swaps=0
        for age in np.unique(long.age[newmask]):
            ix=np.flatnonzero(newmask&(long.age==age))
            if len(ix)<2:continue
            # Deterministic maximum cross-bucket rotation in the same known
            # endpoint age; not synthetic evidence for task training.
            ix=ix[np.argsort(long.bucket[ix],kind='stable')]
            offsets=[(int(np.sum(long.bucket[ix]!=long.bucket[np.roll(ix,k)])),k)for k in range(1,len(ix))]
            count,k=max(offsets,key=lambda z:(z[0],-z[1]))
            delta[ix]=long.delta[np.roll(ix,k)];swaps+=count
        sham=Effects(long.x,delta,long.log_duration,long.age,long.recipe,long.bucket,long.anchor_count,long.endpoint_count)
        wrong,shamfit=fit_metric(B,bank.rate,bank.bucket,L,sham,'diag',h,ys,seed,initial=old[D:],reg=REG/2)
        candidates=dict(initial=old,actual=actual,no_new=np.r_[old[:D],unchanged],same_dose_sham=np.r_[old[:D],wrong])
        outm={};protected=held.age<=28;initial_pred=None
        for k,theta in candidates.items():
            pred=predict_metric(theta,'hard',h,B,bank.rate,Q,held)
            if initial_pred is None:initial_pred=pred
            if not np.array_equal(pred[protected],initial_pred[protected]):raise AssertionError('frozen short block changed')
            outm[k]=stats(pred,held,omit)
        out.append(dict(seed=seed,omit=omit,new_rows=len(new.delta),same_age_cross_bucket_sham_rows=swaps,changed_sham_values=int(np.sum(delta!=long.delta)),
          modes=outm,fit_actual=realfit,fit_no_new=controlfit,fit_sham=shamfit,protected_exact=int(protected.sum())))
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--archive',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.write_text(json.dumps(audit(args.archive,args.result),separators=(',',':'),allow_nan=False))
