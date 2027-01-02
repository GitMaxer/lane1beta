"""Actual MHEALTH feature geometry with simulated missing candidate ball coordinates."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .partial_ball_geometry import partial_ball_membership
from .benchmark_mhealth_context import load,SOURCE_SHA
from .benchmark_observed_facet_bounds import simplex

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((23221,23227,23251,23269,23279,23291),(1,3,6,8,11,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8))
        for person in p[7:]:
            ids=np.flatnonzero(actor==person);rng=np.random.default_rng(seed+int(person)*101)
            for trial in range(12):
                qid,*rest=rng.choice(ids,19,replace=False);cid=rest[:12];anchor=rest[12:];q=z[qid];c=z[anchor]
                # Explicit observed query lies strictly within all balls;
                # same geometric constraint family for every comparator.
                radii=np.sum((c-q)**2,axis=(1,2))+.01
                x=z[cid];truth=[partial_ball_membership(c,radii,v).state for v in x]
                mr=np.random.default_rng(seed+int(person)*20011+trial*97)
                for name in ('random10','random25','random50','whole_device'):
                    mask=mr.random((12,9))<float(name[-2:])/100 if name.startswith('random')else np.zeros((12,9),bool)
                    if name=='whole_device':
                        for j,k in enumerate(mr.integers(3,size=12)):mask[j,k*3:(k+1)*3]=True
                    x=z[cid].copy();x[mask]=np.nan
                    for mode in ('independent','pair','dual'):
                        row=summary.setdefault(name+'/'+mode,dict(n=0,outside=0,inside=0,unknown=0,full_outside=0,full_inside=0,joint=0,pairs=0,dual_calls=0,ms=0.))
                        for v,t in zip(x,truth,strict=True):
                            start=perf_counter();d=partial_ball_membership(c,radii,v,mode=mode);dt=(perf_counter()-start)*1000
                            assert d.state==0 or d.state==t
                            row['n']+=1;row['outside']+=int(d.state==-1);row['inside']+=int(d.state==1);row['unknown']+=int(d.state==0);row['full_outside']+=int(t==-1);row['full_inside']+=int(t==1);row['joint']+=int(d.method.startswith('joint'));row['pairs']+=d.pair_checks;row['dual_calls']+=d.dual_calls;row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual accelerometer descriptors, explicit fully observed prototypes, actual observed query radius criterion and simulated missing candidate facets. Full descriptor ball oracle, not semantic or HKB source authority; repeated actor folds with held groups.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
