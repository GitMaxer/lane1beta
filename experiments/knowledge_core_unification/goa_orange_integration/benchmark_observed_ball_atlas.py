"""Actual HKB observed ball centers, partial source candidates, controlled oracle."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .observed_ball_atlas import AnchorBall,observed_ball_intersection
from .partial_ball_geometry import partial_ball_membership,partial_ball_query

def world(seed,n,regime):
    rng=np.random.default_rng(seed);labels=LABELS[:2]
    names=('a','b','c','q',*(f'c{i}'for i in range(n)))
    b=KnowledgeBody(f'g65-{seed}-{regime}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')})
    vertices=.96*np.eye(3)+.04/3;anchor=np.stack((vertices[0],vertices[1],vertices[2],np.ones(3)/3))
    anchor=np.stack((anchor,np.broadcast_to(np.ones(3)/3,anchor.shape)),axis=1)
    full=rng.dirichlet([1,1,1],size=(n,2));p=np.concatenate((anchor,full));refs=[]
    for i,k in enumerate(names):
        keep=np.array([1])if i>=4 and (i-4)%2 else np.arange(2)
        point=p[i]@_SIMPLEX
        for g in range(2):
            b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{g}',labels=tuple(labels[j]for j in keep),source=f'{k}:{g}'))
        packet_=packet('target',f'src:{k}');f=b.read(packet_);refs.append(FacetRequest(f.anchor,f.identity,packet_))
    spec=RegionSpec('target','scope','target',1,labels,tuple(r.packet for r in refs))
    groups=(AnchorBall(refs[0],.2),AnchorBall(refs[1],.2));positive=groups;exclusions=()
    numeric=((anchor[:2],np.array([.2,.2])),())
    if regime=='triple':
        positive=tuple(AnchorBall(k,.50)for k in refs[:3]);numeric=((anchor[:3],np.array([.5]*3)),())
    elif regime=='excluded_impossible':
        positive=(AnchorBall(refs[0],5.),);exclusions=(groups,);numeric=((anchor[:1],np.array([5.])),((anchor[:2],np.array([.2,.2])),))
    elif regime=='measured_radius':
        positive=tuple(AnchorBall(k,radius_from=refs[3],slack=.01)for k in refs[:3]);numeric=((anchor[:3],np.sum((anchor[:3]-anchor[3])**2,axis=(1,2))+.01),())
    truth=[partial_ball_query(numeric[0],numeric[1],v)[0]for v in full]
    return b,spec,tuple(refs[4:]),positive,exclusions,truth

def run():
    rows=[]
    for seed in (23301,23303,23311):
        for n in (8,32):
            for regime in ('pair','triple','excluded_impossible','measured_radius'):
                b,s,c,g,e,truth=world(seed,n,regime);ns=b._owner.namespace;before=b.dumps()
                for mode in ('independent','pair','dual'):
                    start=perf_counter();r=observed_ball_intersection(b,namespace=ns,spec=s,positive=g,exclusions=e,candidates=c,mode=mode);ms=(perf_counter()-start)*1000
                    states=[v.state for v in r.rows]
                    assert r.scope_complete and b.dumps()==before and all(v==0 or v==t for v,t in zip(states,truth,strict=True))
                    rows.append(dict(seed=seed,n=n,regime=regime,mode=mode,inside=states.count(1),outside=states.count(-1),unknown=states.count(0),source_calls=r.source_calls,source_bytes=r.source_bytes,pair_checks=r.pair_checks,dual_calls=r.dual_calls,ms=ms))
    summary={}
    for regime in ('pair','triple','excluded_impossible','measured_radius'):
        for mode in ('independent','pair','dual'):
            rr=[r for r in rows if r['regime']==regime and r['mode']==mode]
            summary[f'{regime}/{mode}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('inside','outside','unknown','source_calls','source_bytes','pair_checks','dual_calls')},median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual HKB current source API over generated prototype and candidate geometry, full fixture evaluator only. No semantic fact, graph, native or execution authority.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
