"""Actual HKB calls; controlled generated current observations and hidden oracle."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .observed_mixed_atlas import MixedGroup,observed_mixed_intersection
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall

def world(seed,n,regime):
    rng=np.random.default_rng(seed);labels=LABELS[:2]
    names=('a','b','c','q',*(f'c{i}'for i in range(n)))
    b=KnowledgeBody(f'g67-{seed}-{regime}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')})
    vertices=.96*np.eye(3)+.04/3;anchor=np.stack((vertices[0],vertices[1],vertices[2],np.ones(3)/3))
    anchor=np.stack((anchor,np.broadcast_to(np.ones(3)/3,anchor.shape)),axis=1)
    full=rng.dirichlet([1,1,1],size=(n,2));p=np.concatenate((anchor,full));refs=[]
    for i,k in enumerate(names):
        keep=np.array([1])if i>=4 and (i-4)%2 else np.arange(2);point=p[i]@_SIMPLEX
        for g in range(2):
            b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{g}',labels=tuple(labels[j]for j in keep),source=f'{k}:{g}'))
        packet_=packet('target',f'src:{k}');f=b.read(packet_);refs.append(FacetRequest(f.anchor,f.identity,packet_))
    spec=RegionSpec('target','scope','target',1,labels,tuple(r.packet for r in refs))
    positive=MixedGroup((AnchorComparison(refs[1],refs[0]),),(AnchorBall(refs[0],.1),));exclusions=()
    numeric=((1,0,0.,0,.1),)
    if regime=='feasible':
        positive=MixedGroup((AnchorComparison(refs[0],refs[1]),),(AnchorBall(refs[0],.5),));numeric=((0,1,0.,0,.5),)
    elif regime=='measured':
        positive=MixedGroup((AnchorComparison(refs[1],refs[0]),),(AnchorBall(refs[0],radius_from=refs[3],slack=.01),))
        numeric=((1,0,0.,0,float(np.sum((anchor[0]-anchor[3])**2))+.01),)
    elif regime=='excluded':
        exclusions=(positive,);positive=MixedGroup((AnchorComparison(refs[0],refs[1],100.),),(AnchorBall(refs[0],5.),))
        numeric=((0,1,100.,0,5.),(1,0,0.,0,.1))
    truth=[]
    for point in full:
        x=(point@_SIMPLEX).ravel();states=[]
        for near,far,slack,center,radius in numeric:
            a=(anchor[near]@_SIMPLEX).ravel();b0=(anchor[far]@_SIMPLEX).ravel()
            linear=np.sum((x-a)**2)-np.sum((x-b0)**2)-slack
            ball=np.sum((point-anchor[center])**2)-radius
            states.append(-1 if max(linear,ball)>1e-8 else 1 if max(linear,ball)<-1e-8 else 0)
        truth.append(min((states[0],*(-s for s in states[1:]))))
    return b,spec,tuple(refs[4:]),positive,exclusions,truth

def run():
    rows=[]
    for seed in (23901,23909,23911):
        for n in (8,32):
            for regime in ('incompatible','feasible','measured','excluded'):
                b,s,c,g,e,truth=world(seed,n,regime);ns=b._owner.namespace;before=b.dumps()
                for mode in ('independent','separate','pair','dual'):
                    start=perf_counter();r=observed_mixed_intersection(b,namespace=ns,spec=s,positive=g,exclusions=e,candidates=c,mode=mode);ms=(perf_counter()-start)*1000
                    states=[v.state for v in r.rows]
                    assert r.scope_complete and b.dumps()==before and all(v==0 or v==t for v,t in zip(states,truth,strict=True)),(seed,n,regime,mode)
                    rows.append(dict(seed=seed,n=n,regime=regime,mode=mode,inside=states.count(1),outside=states.count(-1),unknown=states.count(0),source_calls=r.source_calls,source_bytes=r.source_bytes,pair_checks=r.pair_checks,dual_calls=r.dual_calls,ms=ms))
    summary={}
    for regime in ('incompatible','feasible','measured','excluded'):
        for mode in ('independent','separate','pair','dual'):
            rr=[r for r in rows if r['regime']==regime and r['mode']==mode]
            summary[f'{regime}/{mode}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('inside','outside','unknown','source_calls','source_bytes','pair_checks','dual_calls')},median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual HKB source-current API over generated observations; explicit chart and ball criterion, static oracle. No semantic fact, graph, native or execution authority.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
