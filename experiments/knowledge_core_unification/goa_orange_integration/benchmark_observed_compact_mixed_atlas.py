"""Actual typed HKB source geometry, controlled constructed oracle."""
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
from .observed_compact_mixed_atlas import observed_compact_mixed_intersection
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall

def world(seed,d,n,regime):
    rng=np.random.default_rng(seed);labels=LABELS[:d]
    names=('a','b','q',*(f'c{i}'for i in range(n)))
    b=KnowledgeBody(f'g77-{seed}-{d}-{regime}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')})
    va=.96*np.eye(3)+.04/3
    a=va[rng.integers(0,3,size=d)];other=va[(a.argmax(-1)+1)%3];q=rng.dirichlet([1,1,1],size=d)
    anchors=np.stack((a,other,q));full=rng.dirichlet([1,1,1],size=(n,d));p=np.concatenate((anchors,full));refs=[]
    for i,k in enumerate(names):
        keep=np.arange(d)if i<3 or i%2 else np.flatnonzero(rng.random(d)>.25)
        if not len(keep):keep=np.array([0])
        point=p[i]@_SIMPLEX
        for g in range(2):b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{g}',labels=tuple(labels[j]for j in keep),source=f'{k}:{g}'))
        pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
    s=RegionSpec('target','scope','target',1,labels,tuple(r.packet for r in refs))
    radius=.08*d;g=MixedGroup((AnchorComparison(refs[1],refs[0]),),(AnchorBall(refs[0],radius),));e=()
    numeric=((1,0,0.,0,radius),)
    if regime=='measured':
        g=MixedGroup((AnchorComparison(refs[1],refs[0]),),(AnchorBall(refs[0],radius_from=refs[2],slack=.01),))
        numeric=((1,0,0.,0,float(np.sum((a-q)**2))+.01),)
    elif regime=='excluded':
        e=(g,);g=MixedGroup((AnchorComparison(refs[0],refs[1],1000.),),(AnchorBall(refs[0],3.*d),))
        numeric=((0,1,1000.,0,3.*d),(1,0,0.,0,radius))
    truth=[]
    for point in full:
        x=(point@_SIMPLEX).ravel();states=[]
        for near,far,slack,center,r in numeric:
            va=(anchors[near]@_SIMPLEX).ravel();vb=(anchors[far]@_SIMPLEX).ravel()
            linear=np.sum((x-va)**2)-np.sum((x-vb)**2)-slack
            ball=np.sum((point-anchors[center])**2)-r
            states.append(-1 if max(linear,ball)>1e-8 else 1 if max(linear,ball)<-1e-8 else 0)
        truth.append(min((states[0],*(-s for s in states[1:]))))
    return b,s,tuple(refs[3:]),g,e,truth

def run():
    rows=[]
    for seed in (24901,24907,24911):
        for d in (9,24,64):
            for regime in ('incompatible','measured','excluded'):
                b,s,c,g,e,truth=world(seed,d,12,regime);ns=b._owner.namespace;before=b.dumps()
                kw=dict(namespace=ns,spec=s,positive=g,exclusions=e,candidates=c)
                t=perf_counter();full=observed_mixed_intersection(b,**kw,mode='dual');dt=(perf_counter()-t)*1000
                arms=[('full_dual',full,dt)]
                for codec,mode,precision in (('box','independent',2),('triangle','independent',3),('triangle','joint',3)):
                    t=perf_counter();r=observed_compact_mixed_intersection(b,**kw,codec=codec,mode=mode,precision=np.full(d,precision),engine='vectorized');dt=(perf_counter()-t)*1000
                    assert r.original_recipe_sha==full.recipe_sha and r.source_calls==full.source_calls and r.source_bytes==full.source_bytes and r.anchors==full.anchors
                    assert all(x.source==y.source for x,y in zip(r.rows,full.rows))
                    arms.append((codec+'_'+mode,r,dt))
                assert arms[1][1].logical_bits==arms[2][1].logical_bits==arms[3][1].logical_bits
                for mode,r,ms in arms:
                    states=[v.state for v in r.rows]
                    assert r.scope_complete and b.dumps()==before and all(v==0 or v==t for v,t in zip(states,truth,strict=True)),(seed,d,regime,mode)
                    rows.append(dict(seed=seed,facets=d,regime=regime,mode=mode,inside=states.count(1),outside=states.count(-1),unknown=states.count(0),source_calls=r.source_calls,source_bytes=r.source_bytes,coordinate_bytes=getattr(r,'coordinate_wire_bytes',0),logical_bits=getattr(r,'logical_bits',0),solvers=getattr(r,'solver_calls',getattr(r,'dual_calls',0)),ms=ms))
    summary={}
    for regime in ('incompatible','measured','excluded'):
        for mode in ('full_dual','box_independent','triangle_independent','triangle_joint'):
            rr=[r for r in rows if r['regime']==regime and r['mode']==mode]
            summary[f'{regime}/{mode}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('inside','outside','unknown','source_calls','source_bytes','coordinate_bytes','logical_bits','solvers')},median_ms=median(r['ms']for r in rr))
    return dict(caveat='Actual typed HKB source reads, constructed coordinates/oracle, 9/24/64 chart facets, half with simulated absent source facets; no native, semantics, graph or source write.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
