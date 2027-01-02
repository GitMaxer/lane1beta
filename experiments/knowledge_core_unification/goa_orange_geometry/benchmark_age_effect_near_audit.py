"""Fixed GEO36 split/source proximity and >5kg/m³ recipe-disjoint sensitivity."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .observed_age_effect_geometry import (ARCHIVE_SHA,XLS_SHA,METRICS,load_effects,scaler,predict_metric,predict_kernel_ridge,predict_ridge)
from .benchmark_observed_age_effect_geometry import stats

def audit(path,result):
    data,_=load_effects(path);prior=json.loads(result.read_text())
    if prior['archive']!=ARCHIVE_SHA or prior['member']!=XLS_SHA or prior['effects_digest']!=data.digest:raise ValueError('pinned observed source')
    out=[]
    for p in prior['panels']:
        g=np.random.default_rng(p['seed']).permutation(np.unique(data.bucket));a=int(.6*len(g));b=int(.8*len(g));omit=p['omit']
        fit=data.subset(np.isin(data.bucket,g[:a])&(data.age!=omit));cal=data.subset(np.isin(data.bucket,g[a:b])&(data.age!=omit));held=data.subset(np.isin(data.bucket,g[b:]))
        if (fit.digest,cal.digest,held.digest)!=(p['fit_digest'],p['cal_digest'],p['held_digest']):raise AssertionError('exact source split replay')
        F=np.unique(fit.x[:,:7],axis=0)
        def proximity(d):
            H,inv=np.unique(d.x[:,:7],axis=0,return_inverse=True)
            z=np.max(abs(H[:,None,:]-F[None,:,:]),axis=2).min(1)
            return dict(recipes=len(H),near_1kg=int(np.sum(z<=1)),near_5kg=int(np.sum(z<=5)),min_Linf=float(z.min())),z[inv]>5
        cd,_=proximity(cal);hd,far=proximity(held);m,s,ys=scaler(fit);X=(fit.x-m)/s;Q=(held.x-m)/s
        rr={}
        for n in set((p['selected_conditional'],p['selected_same'],p['selected_all'],'euclidean','raw_ridge','kernel_ridge')):
            r=p['records'][n];coef=np.asarray(r['coefficients'],float);h=r['h']
            if n in METRICS:pred=predict_metric(coef,n,h,X,fit.rate,Q,held)
            elif n=='kernel_ridge':pred=predict_kernel_ridge(coef,h,X,Q,held)
            else:pred=predict_ridge(coef,Q,held,n)
            full=stats(pred,held,omit)
            if abs(full['mse']-r['held']['mse'])>1e-10:raise AssertionError('exact frozen prediction replay')
            rr[n]=stats(pred,held,omit,far)
        out.append(dict(seed=p['seed'],omit=omit,cal_source_proximity=cd,held_source_proximity=hd,far_effect_rows=int(far.sum()),metrics=rr))
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--archive',type=Path,required=True);a.add_argument('--result',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();args.out.write_text(json.dumps(audit(args.archive,args.result),separators=(',',':'),allow_nan=False))
