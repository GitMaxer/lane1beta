"""G63 paired exact scalar and batched two-row proofs on same source geometry."""
import argparse,json
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .region import Region,SourcePin
from .partial_constraint_geometry import partial_membership
from .benchmark_observed_constraint_atlas import world
from .observed_constraint_atlas import observed_intersection
from .benchmark_mhealth_context import load,SOURCE_SHA
from .benchmark_observed_facet_bounds import simplex

def comparable(r):return replace(r,pair_evals=0,pair_scratch_bytes=0,pair_engine='')
def row_pair_compare(a,b):
    return replace(a,decisions=tuple(map(comparable,a.decisions)))==replace(b,decisions=tuple(map(comparable,b.decisions)))

def controlled():
    rows=[]
    for seed in (23201,23203,23209):
        for n in (8,32):
            for regime in ('contradiction','feasible','excluded_impossible'):
                b,s,c,g,e,truth=world(seed,n,regime);ns=b._owner.namespace;before=b.dumps();results={};timing={}
                for mode in ('pair','pair_batched'):
                    start=perf_counter();r=observed_intersection(b,namespace=ns,spec=s,positive=g,exclusions=e,candidates=c,mode=mode,max_pair_checks=65536);timing[mode]=(perf_counter()-start)*1000;results[mode]=r
                a,r=results['pair'],results['pair_batched']
                assert a.source_calls==r.source_calls and a.source_bytes==r.source_bytes and a.recipe_sha==r.recipe_sha and a.anchors==r.anchors and all(row_pair_compare(x,y)for x,y in zip(a.rows,r.rows,strict=True))
                assert b.dumps()==before and all(x.state==0 or x.state==t for x,t in zip(r.rows,truth,strict=True))
                rows.append(dict(seed=seed,n=n,regime=regime,source_calls=r.source_calls,logical_checks=r.pair_checks,scalar_evals=a.pair_evals,batch_evals=r.pair_evals,peak_scratch=r.pair_scratch_bytes,scalar_ms=timing['pair'],batch_ms=timing['pair_batched']))
    return dict(rows=rows,summary={g:dict(panels=6,**{k:sum(r[k]for r in rows if r['regime']==g)for k in ('source_calls','logical_checks','scalar_evals','batch_evals')},median_speed=median(r['scalar_ms']/r['batch_ms']for r in rows if r['regime']==g),max_scratch=max(r['peak_scratch']for r in rows if r['regime']==g))for g in ('contradiction','feasible','excluded_impossible')})

def external(records):
    actor=np.array([r[0]for r in records]);activity=np.array([r[1]for r in records]);data=np.stack([r[3].ravel()for r in records]);summary={}
    for seed,omitted in zip((23161,23167,23171,23173,23189,23197),(2,5,7,9,10,12)):
        p=np.random.default_rng(seed).permutation(np.arange(1,11));F=np.isin(actor,p[:5])&(activity!=omitted)
        z=simplex(data,data[F].mean(0),np.maximum(data[F].std(0),1e-8));chart=(z@_SIMPLEX).reshape(-1,18)
        for person in p[7:]:
            ids=np.flatnonzero(actor==person);rng=np.random.default_rng(seed+int(person)*101)
            for trial in range(12):
                qid,*rest=rng.choice(ids,25,replace=False);cid=rest[:12];anchors=rest[12:];q=chart[qid];A=[];hi=[]
                for ia,ib in zip(anchors[::2],anchors[1::2],strict=True):
                    a,b=chart[ia],chart[ib]
                    if np.sum((q-a)**2)>np.sum((q-b)**2):a,b=b,a
                    A.append(2*(b-a));hi.append(float(b@b-a@a))
                r=Region('explicit-local-motion',np.asarray(A),np.full(6,-100.),np.asarray(hi),(SourcePin('observed-prototypes',f'{seed}:{person}:{trial}'),));truth=r.membership(chart[cid]);mr=np.random.default_rng(seed+int(person)*20011+trial*97)
                for name in ('random10','random25','random50','whole_device'):
                    mask=mr.random((12,9))<float(name[-2:])/100 if name.startswith('random')else np.zeros((12,9),bool)
                    if name=='whole_device':
                        for j,k in enumerate(mr.integers(3,size=12)):mask[j,k*3:(k+1)*3]=True
                    x=z[cid].copy();x[mask]=np.nan
                    for v,t in zip(x,truth,strict=True):
                        results={}
                        for mode in ('pair','pair_batched','dual'):
                            start=perf_counter();d=partial_membership(r,v,mode=mode);dt=(perf_counter()-start)*1000;results[mode]=d
                            assert d.state==0 or d.state==t
                            stat=summary.setdefault(name+'/'+mode,dict(n=0,outside=0,inside=0,unknown=0,checks=0,evals=0,dual_calls=0,scratch_max=0,ms=0.))
                            stat['n']+=1;stat['outside']+=int(d.state==-1);stat['inside']+=int(d.state==1);stat['unknown']+=int(d.state==0);stat['checks']+=d.pair_checks;stat['evals']+=d.pair_evals;stat['dual_calls']+=d.dual_calls;stat['scratch_max']=max(stat['scratch_max'],d.pair_scratch_bytes);stat['ms']+=dt
                        assert comparable(results['pair'])==comparable(results['pair_batched'])
    return dict(source_sha=SOURCE_SHA,source_windows=len(records),summary=summary,caveat='Paired same observed descriptor and explicit prototype geometric region, simulated missingness. Scalar/batched exact geometric decisions and proofs excluding work telemetry. Scratch named-array proxy, not RSS. Dual stronger independent proposal control.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--controlled',action='store_true');a=p.parse_args()
    print(json.dumps(controlled()if a.controlled else external(load(a.mhealth)),indent=2))
