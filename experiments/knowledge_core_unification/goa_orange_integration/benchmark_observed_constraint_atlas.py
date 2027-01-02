"""Actual HKB observed prototypes and partial candidate source frames."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .observed_constraint_atlas import AnchorComparison,observed_intersection

def world(seed,n,mode):
    rng=np.random.default_rng(seed);labels=LABELS[:2]
    names=('right','left','down','up',*(f'c{i}'for i in range(n)))
    b=KnowledgeBody(f'g62-{seed}-{mode}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')})
    first=np.array([[.64,.38],[.54,.38],[0,-.1],[0,.1]])if mode!='feasible'else np.array([[.18,.2],[.02,.2],[0.,0.],[0,.2]])
    anchors=np.stack((first,np.zeros_like(first)),axis=1);full=rng.dirichlet([1,1,1],size=(n,2))@_SIMPLEX
    coords=np.concatenate((anchors,full),axis=0);refs=[]
    for i,k in enumerate(names):
        keep=np.array([1])if i>=4 and (i-4)%2 else np.arange(2)
        for g in range(2):
            b.write(witness('target',f'src:{k}',k,coords[i,keep].ravel(),f'{k}:{g}',labels=tuple(labels[j]for j in keep),source=f'{k}:{g}'))
        p=packet('target',f'src:{k}');f=b.read(p);refs.append(FacetRequest(f.anchor,f.identity,p))
    spec=RegionSpec('target','scope','target',1,labels,tuple(r.packet for r in refs))
    groups=(AnchorComparison(refs[0],refs[1]),AnchorComparison(refs[2],refs[3]))
    positive=groups;exclusions=()
    if mode=='excluded_impossible':positive=(AnchorComparison(refs[0],refs[1],slack=10.),);exclusions=(groups,)
    a=anchors.reshape(4,4);x=full.reshape(n,4)
    inside=np.array([np.sum((x-a[i])**2,axis=-1)<=np.sum((x-a[j])**2,axis=-1)for i,j in ((0,1),(2,3))]).all(0)
    if mode=='excluded_impossible':inside=~inside
    return b,spec,tuple(refs[4:]),positive,exclusions,np.where(inside,1,-1)

def run():
    rows=[]
    for seed in (23201,23203,23209):
        for n in (8,32):
            for regime in ('contradiction','feasible','excluded_impossible'):
                b,s,c,g,e,truth=world(seed,n,regime);ns=b._owner.namespace;before=b.dumps()
                for mode in ('independent','pair','dual'):
                    start=perf_counter();r=observed_intersection(b,namespace=ns,spec=s,positive=g,exclusions=e,candidates=c,mode=mode);ms=(perf_counter()-start)*1000
                    assert r.scope_complete and r.source_calls==n+4 and b.dumps()==before
                    values=[v.state for v in r.rows]
                    assert all(s==0 or s==t for s,t in zip(values,truth,strict=True))
                    rows.append(dict(seed=seed,n=n,regime=regime,mode=mode,inside=values.count(1),outside=values.count(-1),unknown=values.count(0),source_calls=r.source_calls,source_bytes=r.source_bytes,pair_checks=r.pair_checks,dual_calls=r.dual_calls,ms=ms))
    summary={}
    for regime in ('contradiction','feasible','excluded_impossible'):
        for mode in ('independent','pair','dual'):
            rr=[r for r in rows if r['regime']==regime and r['mode']==mode]
            summary[f'{regime}/{mode}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('inside','outside','unknown','source_calls','source_bytes','pair_checks','dual_calls')},median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual HKB current source API over generated prototype and candidate geometry, hidden complete fixture coordinates evaluator only. No semantic fact, graph/proof source authority or native result.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
