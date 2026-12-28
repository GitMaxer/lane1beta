"""Research-only causal residual prediction with source-group holdout calibration."""
from __future__ import annotations
import torch
from .causal_delay_motif import ridge_fit

def features(seq,t,mode):
    if seq.ndim!=2 or t<7 or t>=len(seq):raise ValueError("invalid native history")
    a=seq[t];b=seq[t-1];c=seq[t-3];d=seq[t-7]
    if mode=="current":f=torch.cat((a,a,a,a))
    elif mode=="delay":f=torch.cat((a,b,c,d))
    elif mode=="innovation":f=torch.cat((a,a-b,a-c,a-d))
    elif mode=="bag":f=torch.cat(((a+b+c+d)/4,)*4)
    else:raise ValueError("unknown history")
    if not torch.isfinite(f).all():raise ValueError("nonfinite history")
    return torch.nn.functional.normalize(f,dim=0)

def fit_select(x,y,prior,folds,residual):
    if len(x)!=len(y) or y.shape!=prior.shape or folds.ndim!=1 or len(folds)!=len(x) or len(torch.unique(folds))<2:raise ValueError("invalid grouped training evidence")
    labels=y-prior if residual else y
    options=[]
    for lam in (.1,1.,10.,100.):
        scores=[]
        for fold in torch.unique(folds):
            tr=folds!=fold;te=~tr;w=ridge_fit(x[tr],labels[tr],lam);scores.append((te,x[te]@w))
        for gamma in ((.5,1.,2.,4.) if residual else (1.,)):
            tp=fp=fn=exact=0
            for te,p in scores:
                a=(gamma*p+prior[te] if residual else p)>0;b=y[te]>0
                tp+=int((a&b).sum());fp+=int((a&~b).sum());fn+=int((~a&b).sum());exact+=int((a==b).all(-1).sum())
            options.append((2*tp/max(1,2*tp+fp+fn),exact,lam,gamma))
    f1,exact,lam,gamma=max(options,key=lambda z:(z[0],z[1],z[2],-z[3]))
    w=ridge_fit(x,labels,lam)
    return w,dict(lam=lam,gamma=gamma,calibration_micro_f1=f1,calibration_exact=exact,options=len(options))

def predict(x,prior,w,params,residual):
    p=x@w
    return (p*params["gamma"]+prior if residual else p)>0
