"""Wave07: evidence acquisition across independent context views.
Grouping of observations is supplied by the experiment's acquisition ID,
not inferred identity. No query label/context passed to encoder. Each source
has fixed support in context ID modulo 8, query contexts exclude support.
Compare independent context vs repeated same context, equal actual view budget.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make,ridge
from chart_consensus import spectral_consensus
from chart_geometry import fit_reg
from chart_kernel import normdist,reject_cal
from chart_admission import nearest

def fit(x,i,j,tr):
    x=x-x[tr].mean(0);z=np.column_stack([x,np.ones(len(x))])
    ctx=np.argmax(z@ridge(x[tr],j[tr],np.arange(8),reg=.3),1)
    target=spectral_consensus(x,i,j,tr,12)
    maps=np.stack([fit_reg(x[tr&(j==q)],target[i[tr&(j==q)]],2.) for q in range(8)])
    mapped=np.einsum('nd,ndk->nk',z,maps[ctx])
    return mapped,ctx

def support_centers(z,i,j,r,ids):
    return np.stack([z[(i==a)&(j==a%8)&(r<2)].mean(0) for a in ids])

def groups(z,i,j,r,ids,nviews,kind):
    # Source-bound group construction here denotes the experimental acquisition
    # protocol (group IDs only); production input to matching is observed vectors.
    out=[];labels=[]
    for a in ids:
        contexts=[(a%8+k)%8 for k in range(1,8)]
        for origin in contexts:
            if kind=='cross':
                chosen=[contexts[(contexts.index(origin)+k)%7] for k in range(nviews)]
                obs=[z[(i==a)&(j==c)&(r==k)][0] for k,c in enumerate(chosen)]
            else: obs=[z[(i==a)&(j==origin)&(r==k)][0] for k in range(nviews)]
            out.append(np.asarray(obs));labels.append(a)
    return np.array(out),np.array(labels)
def evidence(views,labels,cent,ids,method):
    based=views.mean(1)
    ds=normdist(based,cent)
    a,d,m=nearest(ds)
    every=np.stack([normdist(views[:,k,:],cent).argmin(1) for k in range(views.shape[1])],1)
    agree=np.mean(every==a[:,None],1)
    # Agreement gate fixed, no heldout selection; candidate score sum agrees
    # with centroid distance for squared Euclidean, so must not claim independent
    # evidence from algebraically equivalent aggregation.
    valid=np.ones(len(a),bool)if method=='average' else agree>=.75
    return dict(correct=ids[a]==labels,dist=np.where(valid,d,np.inf),agreement=agree,valid=valid)
def run(seed,mode):
    x,i,j,r=make(seed,mode,n=112,nrep=7)
    tr=(i<48)&((j-i)%8>=2);z,ctx=fit(x,i,j,tr)
    res={}
    for n in (1,2,4,7):
        for kind in ('cross','repeat'):
            cc=support_centers(z,i,j,r,np.arange(48,64));tt=support_centers(z,i,j,r,np.arange(80,96))
            kcv,kcl=groups(z,i,j,r,np.arange(48,64),n,kind)
            ucv,ucl=groups(z,i,j,r,np.arange(64,80),n,kind)
            ktv,ktl=groups(z,i,j,r,np.arange(80,96),n,kind)
            utv,utl=groups(z,i,j,r,np.arange(96,112),n,kind)
            for method in ('average','agree'):
                kc=evidence(kcv,kcl,cc,np.arange(48,64),method)
                uc=evidence(ucv,ucl,cc,np.arange(48,64),method)
                kt=evidence(ktv,ktl,tt,np.arange(80,96),method)
                ut=evidence(utv,utl,tt,np.arange(80,96),method)
                # calibration quantile grid excludes inadmissible +inf observations.
                ds=kc['dist'][np.isfinite(kc['dist'])]
                thresholds=np.r_[-1.,np.quantile(ds,np.linspace(0,1,100))] if len(ds) else np.array([-1.])
                t=float(max((((kc['dist']<=a)&kc['correct']).mean(),-(uc['dist']<=a).mean(),-a,a)
                    for a in thresholds if (uc['dist']<=a).mean()<=.01)[-1])
                a=kt['dist']<=t;b=ut['dist']<=t
                res[f'{n}_{kind}_{method}']=dict(top1=float(kt['correct'].mean()),
                    correct_accepted=float((a&kt['correct']).mean()),wrong_accepted=float((a&~kt['correct']).mean()),
                    unknown_accepted=float(b.mean()),cal_fpr=float((uc['dist']<=t).mean()),
                    known_agreement=float(kt['agreement'].mean()),unknown_agreement=float(ut['agreement'].mean()))
    return res
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2579,2593,2609,2621,2647]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for tag in next(iter(c.values())):
            print(tag,{k:round(float(np.mean([v[tag][k] for v in c.values()])),4) for k in ['top1','correct_accepted','wrong_accepted','unknown_accepted','cal_fpr']})
if __name__=='__main__':main()
