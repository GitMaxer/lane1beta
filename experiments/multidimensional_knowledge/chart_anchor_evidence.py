"""Wave08: append evidence fibers vs rewrite one stable anchor.
Fixed two support observations per ID, either same context or distinct. 
Query never sees support group IDs other than candidate inventory, no target
identity/context labels. Acquisition grouping supplied as controlled protocol.
Equal observed vector counts. Compare anchored base, mean rewrite, pair
evidence distance and strict witness agreement. Calibrate on independent IDs.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make
from chart_multiview import fit,groups
from chart_kernel import normdist
from chart_admission import nearest

def support(z,i,j,r,ids,kind):
    rows=[]
    for a in ids:
        base=z[(i==a)&(j==a%8)&(r==0)][0]
        c=a%8 if kind=='repeat' else (a%8+1)%8
        extra=z[(i==a)&(j==c)&(r==1)][0]
        rows.append([base,extra])
    return np.asarray(rows)
def query_groups(z,i,j,r,ids,nviews):
    # Exclude both potential support contexts in both arms, exact matched queries.
    out=[];labels=[]
    for a in ids:
        contexts=[(a%8+k)%8 for k in range(2,8)]
        for origin in contexts:
            chosen=[contexts[(contexts.index(origin)+k)%6] for k in range(nviews)]
            obs=[z[(i==a)&(j==c)&(r==k)][0] for k,c in enumerate(chosen)]
            out.append(np.asarray(obs));labels.append(a)
    return np.array(out),np.array(labels)
def evidence(q,labels,s,ids,method):
    cen=q.mean(1)
    d0=normdist(cen,s[:,0,:]);d1=normdist(cen,s[:,1,:])
    a0=d0.argmin(1);a1=d1.argmin(1)
    if method=='anchor_only':d=d0
    elif method=='mean_rewrite':d=normdist(cen,s.mean(1))
    elif method=='two_fibers':d=(d0+d1)/2.
    elif method=='strict_fibers':d=(d0+d1)/2.
    else:raise ValueError(method)
    a,da,ma=nearest(d)
    if method=='strict_fibers':da=np.where((a0==a1)&(a==a0),da,np.inf)
    return dict(correct=ids[a]==labels,dist=da)
def calibrate(k,u):
    ds=k['dist'][np.isfinite(k['dist'])]
    ts=np.r_[-1.,np.quantile(ds,np.linspace(0,1,100))] if len(ds) else np.array([-1.])
    return float(max((((k['dist']<=a)&k['correct']).mean(),-(u['dist']<=a).mean(),-a,a)
                for a in ts if (u['dist']<=a).mean()<=.01)[-1])
def run(seed,mode):
    x,i,j,r=make(seed,mode,n=112,nrep=6)
    tr=(i<48)&((j-i)%8>=2);z,ctx=fit(x,i,j,tr)
    res={}
    for n in (1,3,6):
        qkc,lkc=query_groups(z,i,j,r,np.arange(48,64),n)
        quc,luc=query_groups(z,i,j,r,np.arange(64,80),n)
        qkt,lkt=query_groups(z,i,j,r,np.arange(80,96),n)
        qut,lut=query_groups(z,i,j,r,np.arange(96,112),n)
        for kind in ('repeat','cross'):
            sc=support(z,i,j,r,np.arange(48,64),kind);st=support(z,i,j,r,np.arange(80,96),kind)
            for method in ('anchor_only','mean_rewrite','two_fibers','strict_fibers'):
                kc=evidence(qkc,lkc,sc,np.arange(48,64),method)
                uc=evidence(quc,luc,sc,np.arange(48,64),method)
                kt=evidence(qkt,lkt,st,np.arange(80,96),method)
                ut=evidence(qut,lut,st,np.arange(80,96),method)
                t=calibrate(kc,uc);a=kt['dist']<=t;b=ut['dist']<=t
                res[f'{n}_{kind}_{method}']=dict(top1=float(kt['correct'].mean()),
                    correct_accepted=float((a&kt['correct']).mean()),wrong_accepted=float((a&~kt['correct']).mean()),
                    unknown_accepted=float(b.mean()),cal_fpr=float((uc['dist']<=t).mean()))
    return res
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2657,2671,2689,2707,2719]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for tag in next(iter(c.values())):
            print(tag,{k:round(float(np.mean([v[tag][k] for v in c.values()])),4) for k in ['top1','correct_accepted','wrong_accepted','unknown_accepted','cal_fpr']})
if __name__=='__main__':main()
