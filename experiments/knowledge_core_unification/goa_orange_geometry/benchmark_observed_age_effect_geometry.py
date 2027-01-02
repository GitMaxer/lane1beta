"""GEO36 detached same-recipe lab measured age consequence prediction."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from .observed_age_effect_geometry import (ARCHIVE_SHA,XLS_SHA,D,REG,BANDWIDTHS,RIDGES,METRICS,RAW,load_effects,scaler,fit_metric,predict_metric,
    fit_ridge,predict_ridge,fit_kernel_ridge,predict_kernel_ridge,task_gate,nparams)
from .predictive_geometry_uncertainty import group_weights

PANELS=tuple(zip((360901,360907,360913,360921,360927,360933),(7,14,28,56,90,100)))
SAME=('euclidean','diag','rank1')
ALL=SAME+('full',)+RAW

def timing(fn,n=1):
    a=[];v=None
    for _ in range(n):
        t=time.perf_counter();v=fn();a.append((time.perf_counter()-t)*1e3)
    return float(np.median(a)),v

def stats(pred,data,omit,mask=None):
    if mask is None:mask=np.ones(len(data.delta),bool)
    e=np.asarray(pred)-data.delta;g=data.bucket
    def part(m):
        m=m&mask
        if not m.any():return dict(n=0,buckets=0,mse=None,rmse=None,mae=None,sign_agreement=None)
        w=group_weights(g[m]);mse=float(w@(e[m]**2))
        return dict(n=int(m.sum()),buckets=len(np.unique(g[m])),mse=mse,rmse=float(np.sqrt(mse)),mae=float(w@abs(e[m])),
           sign_agreement=float(w@(np.sign(pred[m])==np.sign(data.delta[m])).astype(float)))
    d=part(mask);d['omitted']=part(data.age==omit);d['known']=part(data.age!=omit)
    d['short']=part(data.age<=28);d['long']=part(data.age>28)
    d['per_bucket']={str(int(k)):part(g==k)['mse']for k in np.unique(g[mask])}
    return d

def digest(a):
    v=np.ascontiguousarray(a,dtype='<f8');return hashlib.sha256(v.tobytes()).hexdigest()

def fit_models(fit,cal,seed,omit):
    m,s,ys=scaler(fit);X=(fit.x-m)/s;C=(cal.x-m)/s;bank_bytes=X.nbytes+fit.rate.nbytes;records={};models={}
    for mode in METRICS+RAW:
        choices=[]
        if mode in METRICS:
            for h in BANDWIDTHS:
                ms,(theta,st)=timing(lambda:fit_metric(X,fit.rate,fit.bucket,X,fit,mode,h,ys,seed))
                cm,p=timing(lambda:predict_metric(theta,mode,h,X,fit.rate,C,cal))
                choices.append(dict(h=h,lambda_=None,coef=theta,fit=st,fit_ms=ms,cal_ms=cm,cal=stats(p,cal,omit)))
        elif mode=='kernel_ridge':
            for h in BANDWIDTHS:
                for lam in RIDGES:
                    ms,coef=timing(lambda:fit_kernel_ridge(X,fit,h,lam))
                    cm,p=timing(lambda:predict_kernel_ridge(coef,h,X,C,cal))
                    choices.append(dict(h=h,lambda_=lam,coef=coef,fit=dict(converged=True),fit_ms=ms,cal_ms=cm,cal=stats(p,cal,omit)))
        else:
            for lam in ((RIDGES[0],)if mode=='constant'else RIDGES):
                ms,coef=timing(lambda:fit_ridge(X,fit,mode,lam))
                cm,p=timing(lambda:predict_ridge(coef,C,cal,mode))
                choices.append(dict(h=None,lambda_=lam,coef=coef,fit=dict(converged=True),fit_ms=ms,cal_ms=cm,cal=stats(p,cal,omit)))
        r=min(choices,key=lambda a:a['cal']['mse']);coef=r['coef'];models[mode]=(coef,r['h'])
        rec={k:v for k,v in r.items()if k!='coef'}
        params=coef.nbytes;extra=bank_bytes if mode in METRICS else X.nbytes if mode=='kernel_ridge'else 0
        # Input scale and center common; exact bank/rate/alpha arrays charged.
        rec.update(coefficients=coef.tolist(),coefficient_sha=digest(coef),coefficient_bytes=params,
          source_bank_bytes=extra,scale_bytes=2*D*8,retained_numeric_bytes=params+extra+2*D*8+(8 if r['h']is not None else 0),
          all_cal=[dict(h=c['h'],lambda_=c['lambda_'],mse=c['cal']['mse'],fit=c['fit'])for c in choices])
        records[mode]=rec
    return m,s,X,models,records

def evaluate_models(fit,held,m,s,X,models,records,omit):
    q=(held.x-m)/s
    for mode,(coef,h)in models.items():
        if mode in METRICS:ms,p=timing(lambda:predict_metric(coef,mode,h,X,fit.rate,q,held),3)
        elif mode=='kernel_ridge':ms,p=timing(lambda:predict_kernel_ridge(coef,h,X,q,held),3)
        else:ms,p=timing(lambda:predict_ridge(coef,q,held,mode),3)
        records[mode]['held']=stats(p,held,omit);records[mode]['held_ms']=ms

def compare(records,a,b):
    out={}
    for sp in ('cal','held'):
        x=records[a][sp];y=records[b][sp];gain=1-x['mse']/y['mse'];wins=sum(x['per_bucket'][k]<y['per_bucket'][k]for k in y['per_bucket']);n=len(y['per_bucket'])
        out[sp]=dict(relative_gain=gain,buckets_improved=wins,buckets=n,pass_gate=bool(gain>=.05 and wins>n/2))
    out['joint']=out['cal']['pass_gate']and out['held']['pass_gate']
    return out

def revision_prepare(fit,cal,seed,omit):
    buckets=np.random.default_rng(seed+1907).permutation(np.unique(fit.bucket));n=max(2,int(.7*len(buckets)))
    bank=fit.subset(np.isin(fit.bucket,buckets[:n]));credit=fit.subset(np.isin(fit.bucket,buckets[n:]))
    long_b=np.unique(credit.bucket[credit.age>28])
    if len(long_b)<4 or len(np.unique(credit.bucket[credit.age<=28]))<2:return dict(refused='insufficient separate credit bucket support')
    u=np.random.default_rng(seed+7411).permutation(long_b);new_b=u[len(u)//2:]
    withheld=(credit.age>28)&np.isin(credit.bucket,new_b);initial=credit.subset(~withheld);new=credit.subset(withheld)
    if not np.any(initial.age>28)or not np.any(initial.age<=28):return dict(refused='initial task support absent')
    m,s,ys=scaler(bank);B=(bank.x-m)/s;I=(initial.x-m)/s;C=(cal.x-m)/s;Z=(credit.x-m)/s
    out={};long=credit.subset(credit.age>28);L=(long.x-m)/s
    for mode in ('hard','diag'):
        choices=[]
        for h in BANDWIDTHS:
            t,st=fit_metric(B,bank.rate,bank.bucket,I,initial,mode,h,ys,seed)
            p=predict_metric(t,mode,h,B,bank.rate,C,cal);choices.append((stats(p,cal,omit)['mse'],h,t,st))
        val,h,old,st=min(choices,key=lambda a:a[0])
        if mode=='hard':
            longtheta,up=fit_metric(B,bank.rate,bank.bucket,L,long,'diag',h,ys,seed,initial=old[D:],reg=REG/2)
            revised=np.r_[old[:D],longtheta]
            if not np.array_equal(old[:D],revised[:D]):raise AssertionError('protected task metric block modified')
        else:revised,up=fit_metric(B,bank.rate,bank.bucket,Z,credit,'diag',h,ys,seed,initial=old)
        out[mode]=dict(h=h,old=old,revised=revised,initial_fit=st,update_fit=up,initial_cal_mse=val,all_cal=[dict(mse=c[0],h=c[1])for c in choices])
    return dict(bank=bank,B=B,m=m,s=s,initial_count=len(initial.delta),new_count=len(new.delta),credit_count=len(credit.delta),initial_buckets=len(np.unique(initial.bucket)),new_buckets=len(np.unique(new.bucket)),
       bank_buckets=len(np.unique(bank.bucket)),initial_digest=initial.digest,new_digest=new.digest,bank_digest=bank.digest,modes=out)

def revision_held(rev,held,omit):
    if 'refused'in rev:return rev
    bank=rev['bank'];q=(held.x-rev['m'])/rev['s'];res={}
    protected=held.age<=28;affected=~protected
    for mode,r in rev['modes'].items():
        a=predict_metric(r['old'],mode,r['h'],rev['B'],bank.rate,q,held);b=predict_metric(r['revised'],mode,r['h'],rev['B'],bank.rate,q,held)
        changed=a!=b
        if mode=='hard'and not np.array_equal(a[protected],b[protected]):raise AssertionError('protected task prediction changed')
        res[mode]=dict(h=r['h'],initial_fit=r['initial_fit'],update_fit=r['update_fit'],initial_cal_mse=r['initial_cal_mse'],all_cal=r['all_cal'],
          old_coefficients=r['old'].tolist(),updated_coefficients=r['revised'].tolist(),protected_count=int(protected.sum()),protected_changed=int(np.sum(changed&protected)),
          affected_count=int(affected.sum()),affected_changed=int(np.sum(changed&affected)),before=stats(a,held,omit),after=stats(b,held,omit))
    pure=sum(np.all(protected[held.bucket==g])for g in np.unique(held.bucket))
    return dict(bank_rows=len(bank.delta),bank_buckets=rev['bank_buckets'],initial_credit_rows=rev['initial_count'],new_actual_long_credit_rows=rev['new_count'],credit_rows=rev['credit_count'],
       initial_credit_buckets=rev['initial_buckets'],new_credit_buckets=rev['new_buckets'],bank_digest=rev['bank_digest'],initial_digest=rev['initial_digest'],new_digest=rev['new_digest'],
       protected_only_held_buckets=int(pure),modes=res)

def panel(data,seed,omit):
    start=time.perf_counter();groups=np.random.default_rng(seed).permutation(np.unique(data.bucket));n=len(groups);a=int(.6*n);b=int(.8*n)
    fm=np.isin(data.bucket,groups[:a])&(data.age!=omit);cm=np.isin(data.bucket,groups[a:b])&(data.age!=omit);hm=np.isin(data.bucket,groups[b:])
    fit=data.subset(fm);cal=data.subset(cm);held=data.subset(hm)
    for x,y in ((fit,cal),(fit,held),(cal,held)):
        if set(x.bucket)&set(y.bucket)or set(x.recipe)&set(y.recipe):raise AssertionError('source recipe/bucket leakage')
    m,s,X,models,records=fit_models(fit,cal,seed,omit)
    conditional=min(('hard','soft'),key=lambda k:records[k]['cal']['mse']);same=min(SAME,key=lambda k:records[k]['cal']['mse']);allc=min(ALL,key=lambda k:records[k]['cal']['mse'])
    rev=revision_prepare(fit,cal,seed,omit)
    # Freeze all CAL selections and actual new-credit update before HELD labels.
    evaluate_models(fit,held,m,s,X,models,records,omit);r=revision_held(rev,held,omit)
    gs=compare(records,conditional,same);ga=compare(records,conditional,allc)
    return dict(seed=seed,omit=omit,fit_count=len(fit.delta),cal_count=len(cal.delta),held_count=len(held.delta),fit_buckets=len(np.unique(fit.bucket)),cal_buckets=len(np.unique(cal.bucket)),held_buckets=len(np.unique(held.bucket)),
       fit_recipes=len(np.unique(fit.recipe)),cal_recipes=len(np.unique(cal.recipe)),held_recipes=len(np.unique(held.recipe)),fit_digest=fit.digest,cal_digest=cal.digest,held_digest=held.digest,
       selected_conditional=conditional,selected_same=same,selected_all=allc,gates_same=gs,gates_all=ga,joint=bool(gs['joint']and ga['joint']and records[conditional]['fit']['converged']),
       records=records,source_scale=s.tolist(),revision=r,wall_seconds=time.perf_counter()-start)
def run(path,out,panel_index=None,resume=False):
    data,meta=load_effects(path);receipts=meta.pop('receipts');meta['receipt_sha256']=hashlib.sha256(json.dumps(receipts,separators=(',',':')).encode()).hexdigest()
    print('source',meta,data.digest,flush=True);rows=[]
    if resume:
        old=json.loads(out.read_text());rows=old['panels']
        if old['archive']!=ARCHIVE_SHA or old['effects_digest']!=data.digest:raise ValueError('source changed')
    keys={r['seed']for r in rows}
    for i,(seed,omit)in enumerate(PANELS):
        if (panel_index is not None and i!=panel_index)or seed in keys:continue
        r=panel(data,seed,omit);rows.append(r)
        obj=dict(archive=ARCHIVE_SHA,member=XLS_SHA,effects_digest=data.digest,source=meta,panels=rows)
        tmp=out.with_name(out.name+'.tmp');tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));tmp.replace(out)
        print(seed,omit,r['selected_conditional'],r['selected_same'],r['selected_all'],r['gates_same'],r['gates_all'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--archive',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--panel',type=int);a.add_argument('--resume',action='store_true');args=a.parse_args();run(args.archive,args.out,args.panel,args.resume)
