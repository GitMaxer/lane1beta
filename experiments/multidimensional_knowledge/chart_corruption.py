"""Wave09: contradictory source-bound evidence, virtual centroids, rejection.
Training/validation/test identity groups disjoint. A single wrong support
association is injected into 0/25/50% candidate IDs using a fixed permutation.
The learner sees only observed vectors and declared candidate/source IDs.
Calibrate on matching corruption regime; separate clean-calibration shift.
"""
import argparse,json
from pathlib import Path
import numpy as np
from pair_geometry import make
from chart_multiview import fit
from chart_anchor_evidence import support,query_groups,calibrate
from chart_kernel import normdist
from chart_admission import nearest

def damage(s,frac,seed):
    rr=np.random.default_rng(seed)
    n=len(s);count=int(frac*n)
    a=rr.permutation(n)[:count]
    out=s.copy()
    # Fixed derangement among selected IDs; no changing candidate's base anchor.
    if count>1:out[a,1]=s[np.roll(a,1),1]
    return out,set(a.tolist())

def ev(q,labels,s,ids,method,spread_cap=None):
    cen=q.mean(1)
    d0=normdist(cen,s[:,0]);d1=normdist(cen,s[:,1])
    spread=((s[:,0]-s[:,1])**2).sum(1)/4
    # Mean is a *virtual* location: no anchor writes.
    dmean=normdist(cen,s.mean(1))
    # Corrected two-fiber representation must match virtual mean mathematically.
    assert np.allclose((d0+d1)/2-spread[None,:],dmean,atol=1e-10,rtol=1e-10)
    if method=='anchor':d=d0
    elif method=='mean':d=dmean
    elif method in ('sum','strict','spread_guard'):d=(d0+d1)/2
    else:raise ValueError(method)
    if method=='spread_guard':
        assert spread_cap is not None
        d=np.where(spread[None,:]<=spread_cap,d,np.inf)
    a,da,ma=nearest(d);a0=d0.argmin(1);a1=d1.argmin(1)
    if method=='strict':da=np.where((a0==a1)&(a==a0),da,np.inf)
    return dict(correct=ids[a]==labels,dist=da,candidate=a,spread=spread)
def run(seed,mode):
    x,i,j,r=make(seed,mode,n=112,nrep=6)
    tr=(i<48)&((j-i)%8>=2);z,ctx=fit(x,i,j,tr)
    ids_c=np.arange(48,64);ids_t=np.arange(80,96)
    clean_c=support(z,i,j,r,ids_c,'cross');clean_t=support(z,i,j,r,ids_t,'cross')
    qkc,lkc=query_groups(z,i,j,r,ids_c,6);quc,luc=query_groups(z,i,j,r,np.arange(64,80),6)
    qkt,lkt=query_groups(z,i,j,r,ids_t,6);qut,lut=query_groups(z,i,j,r,np.arange(96,112),6)
    # Clean support spread cap determined from heldout calibration IDs only; no
    # test source labels and no clean/corrupt target knowledge at inference.
    cap=float(np.quantile(((clean_c[:,0]-clean_c[:,1])**2).sum(1)/4,.90))
    res={}
    for frac in [0.,.25,.5]:
        sc,dam_c=damage(clean_c,frac,seed+100)
        st,dam_t=damage(clean_t,frac,seed+200)
        for method in ('anchor','mean','sum','strict','spread_guard'):
            for cal_mode in ('matched','clean'):
                cal= sc if cal_mode=='matched' else clean_c
                kc=ev(qkc,lkc,cal,ids_c,method,cap);uc=ev(quc,luc,cal,ids_c,method,cap)
                kt=ev(qkt,lkt,st,ids_t,method,cap);ut=ev(qut,lut,st,ids_t,method,cap)
                t=calibrate(kc,uc);a=kt['dist']<=t;b=ut['dist']<=t
                damaged=np.isin(kt['candidate'],list(dam_t))
                res[f'{frac}_{method}_{cal_mode}']=dict(top1=float(kt['correct'].mean()),
                    correct_accepted=float((a&kt['correct']).mean()),wrong_accepted=float((a&~kt['correct']).mean()),
                    unknown_accepted=float(b.mean()),cal_fpr=float((uc['dist']<=t).mean()),
                    accepted_damaged_candidate=float((a&damaged).mean()),
                    damaged_support_excluded=float(np.mean(kt['spread'][list(dam_t)]>cap)) if dam_t else 0.)
    return res
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[2741,2753,2767,2791,2801]);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    res={m:{str(s):run(s,m) for s in a.seeds} for m in ['additive','overlap','nonlinear']}
    a.output.write_text(json.dumps(res,indent=2))
    for mode,c in res.items():
        print(mode)
        for tag in next(iter(c.values())):
            if tag.endswith('_clean') and not tag.startswith('0.0'):continue
            print(tag,{k:round(float(np.mean([v[tag][k] for v in c.values()])),4) for k in ['top1','correct_accepted','wrong_accepted','unknown_accepted','accepted_damaged_candidate','damaged_support_excluded']})
if __name__=='__main__':main()
