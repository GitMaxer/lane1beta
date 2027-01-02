"""G31 source-unavailable task: early target-device data omitted by policy.
Same public MHEALTH corpus, exploratory new predeclared splits.
"""
from pathlib import Path
from statistics import median
from itertools import product
import argparse,json
import numpy as np
from .benchmark_mhealth_context import load,split,GRID,accuracy,factor_design,SOURCE_SHA
from .relative_orientation import RelativeBatch,RelativeMetric

def mask_target(batch):
    a=batch.near.reshape(-1,3,6).copy();b=batch.far.reshape(-1,3,6).copy()
    a[np.arange(len(a)),batch.context]=0.;b[np.arange(len(b)),batch.context]=0.
    return RelativeBatch(a.reshape(-1,18),b.reshape(-1,18),batch.context,batch.groups,batch.version)

def missing_grid(batch):
    z=factor_design(batch);out=[]
    for j in range(3):
        keep=batch.context==j
        out.append(max((w for w in GRID if w[j]==0),key=lambda w:(accuracy(z@w,batch,keep),-np.count_nonzero(w),tuple(w))))
    return np.asarray(out)

def run(rows):
    results=[]
    for seed,omitted in zip((5591,5609,5623,5651,5669,5683,5711,5737),(2,3,5,6,8,9,11,12)):
        actor=np.random.default_rng(seed).permutation(np.arange(1,11));(a,at),(b,bt),(c,ct)=split(rows,(actor[:5],actor[5:7],actor[7:]),omitted,seed)
        # Entire relevant device's early source chart omitted in each context.
        a,b,c=map(mask_target,(a,b,c));za,zb,zc=map(factor_design,(a,b,c))
        learned=missing_grid(a);models={'uniform_available':(1-np.eye(3))/2,'fit_grid':learned}
        models['fit_single']=np.stack([max((w for w in np.eye(3)if w[j]==0),key=lambda w:accuracy(za@w,a,a.context==j))for j in range(3)])
        diag=RelativeMetric.fit(a,0,'diagonal')
        def pred(batch,z,m):return np.sum(z*m[batch.context],axis=1)
        # Strong best CAL routing among all 2^3 observed single chart policies.
        routes=tuple(np.eye(3)[list(i)]for i in product(*[tuple(k for k in range(3)if k!=j)for j in range(3)]))
        models['cal_best_single']=max(routes,key=lambda m:accuracy(pred(b,zb,m),b))
        cal={n:accuracy(pred(b,zb,m),b)for n,m in models.items()};cal['diagonal']=accuracy(diag.margin(b),b)
        control=max((n for n in cal if n!='fit_grid'),key=lambda n:cal[n]);cm=diag.margin(b)if control=='diagonal'else pred(b,zb,models[control])
        gm=pred(b,zb,learned);group_gains=[accuracy(gm,b,np.asarray(b.groups)==g)-accuracy(cm,b,np.asarray(b.groups)==g)for g in sorted(set(b.groups))]
        selected='fit_grid'if cal['fit_grid']>cal[control]+.03 and min(group_gains)>0 else control
        held={n:accuracy(pred(c,zc,m),c)for n,m in models.items()};held['diagonal']=accuracy(diag.margin(c),c)
        results.append(dict(seed=seed,omitted=omitted,fit_people=actor[:5].tolist(),cal_people=actor[5:7].tolist(),held_people=actor[7:].tolist(),fit_triplets=len(a.near),cal_triplets=len(b.near),held_triplets=len(c.near),selected=selected,control=control,cal_accuracy=cal,held_accuracy=held,group_cal_gains=group_gains,fit_grid=learned.tolist(),fit_grid_mean_active=float(np.mean(np.count_nonzero(learned,axis=1))),grid_bytes=learned.nbytes,diagonal_bytes=diag.numeric_nbytes))
    return dict(caveat='MHEALTH observational movement; potentially available chart intentionally omitted, not real equipment failure. Source target device acceleration masked per context before scoring/fit. FIT/CAL/HELD actor disjoint, omitted activity absent FIT/CAL, two CAL actors; new seeds on same corpus, not independent confirmation. No health/causal/HKB/native claim.',source_sha=SOURCE_SHA,source='https://doi.org/10.24432/C5TW22',summary=dict(panels=len(results),promotions=sum(r['selected']=='fit_grid'for r in results),held_wins=sum(r['held_accuracy'][r['selected']]>r['held_accuracy'][r['control']]for r in results),median_selected=median(r['held_accuracy'][r['selected']]for r in results),median_control=median(r['held_accuracy'][r['control']]for r in results),held_triplets=sum(r['held_triplets']for r in results),median_active=median(r['fit_grid_mean_active']for r in results)),rows=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args();print(json.dumps(run(load(a.mhealth)),indent=2))
