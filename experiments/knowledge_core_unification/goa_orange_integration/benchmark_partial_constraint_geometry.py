"""Actual MHEALTH geometry; simulated missing candidate facets, no source authority."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .region import Region,SourcePin
from .partial_constraint_geometry import partial_membership
from .benchmark_mhealth_context import load,SOURCE_SHA
from .benchmark_observed_facet_bounds import simplex

def run(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((23161,23167,23171,23173,23189,23197),(2,5,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8))
        chart=(z@_SIMPLEX).reshape(-1,18)
        for person in p[7:]:
            ids=np.flatnonzero(actor==person);rng=np.random.default_rng(seed+int(person)*101)
            for trial in range(12):
                qid,*rest=rng.choice(ids,25,replace=False);cid=rest[:12];anchors=rest[12:];q=chart[qid]
                A=[];hi=[]
                for ia,ib in zip(anchors[::2],anchors[1::2],strict=True):
                    a,b=chart[ia],chart[ib]
                    if np.sum((q-a)**2)>np.sum((q-b)**2):a,b=b,a
                    A.append(2*(b-a));hi.append(float(b@b-a@a))
                r=Region('explicit-local-motion',np.asarray(A),np.full(6,-100.),np.asarray(hi),(SourcePin('observed-prototypes',f'{seed}:{person}:{trial}'),))
                actual=r.membership(chart[cid]);mr=np.random.default_rng(seed+int(person)*20011+trial*97)
                for name in ('random10','random25','random50','whole_device'):
                    mask=mr.random((12,9))<float(name[-2:])/100 if name.startswith('random')else np.zeros((12,9),bool)
                    if name=='whole_device':
                        for j,k in enumerate(mr.integers(3,size=12)):mask[j,k*3:(k+1)*3]=True
                    x=z[cid].copy();x[mask]=np.nan
                    for mode in ('independent','pair','dual'):
                        row=summary.setdefault(name+'/'+mode,dict(n=0,outside=0,inside=0,unknown=0,full_outside=0,full_inside=0,joint=0,pairs=0,dual_calls=0,ms=0.))
                        for v,truth in zip(x,actual,strict=True):
                            start=perf_counter();d=partial_membership(r,v,mode=mode);dt=(perf_counter()-start)*1000
                            if d.state!=0 and d.state!=truth:raise AssertionError('unsafe geometric classification')
                            row['n']+=1;row['outside']+=int(d.state==-1);row['inside']+=int(d.state==1);row['unknown']+=int(d.state==0)
                            row['full_outside']+=int(truth==-1);row['full_inside']+=int(truth==1)
                            row['joint']+=int(d.method.startswith('joint'));row['pairs']+=d.pair_checks;row['dual_calls']+=d.dual_calls;row['ms']+=dt
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Actual accelerometer features, simulated missing facets, explicit observed prototype halfspaces, independent actor folds within repeated seeds, exact full descriptor geometry oracle (not semantics). Numeric wall times include validation and solver/pair work; no actual HKB current source proof in this external diagnostic.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(load(a.mhealth)),indent=2))
