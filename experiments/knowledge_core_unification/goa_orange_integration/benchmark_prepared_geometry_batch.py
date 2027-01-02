"""Repeated heterogeneous geometry, actual stock HKB reads in both arms."""
from dataclasses import replace
from json import dumps
from statistics import median
from time import perf_counter
from unittest.mock import patch
import numpy as np
from ..hkb.body import KnowledgeBody,Frame
from ..hkb.contract import LABELS,decode,encode
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .observed_mixed_atlas import MixedGroup
from .observed_constraint_atlas import AnchorComparison
from .observed_ball_atlas import AnchorBall
from .current_phase_image import PhaseBasis
from .multi_scope_phase_expression import ScopedPhaseAtom
from .current_geometry_batch import (CompactMixedPlan,PhaseRankPlan,PhasePairPlan,MultiScopePhasePlan,execute_current_geometry_batch)
from .prepared_geometry_batch import PreparedGeometryBatch


def fixture(seed,d,n,planes):
    rng=np.random.default_rng(seed+d+n);names=tuple(f'e{i:03}'for i in range(n+4));labels=LABELS[:d]
    body=KnowledgeBody(f'n45-{seed}-{d}-{n}',(*names,*(f'src:{name}'for name in names)),{'loc':('observer','object')})
    for i,name in enumerate(names):
        keep=d if i<4 or i%3==0 else d//2
        v=rng.dirichlet([1.2,1.3,1.4],keep)@_SIMPLEX
        for j in range(2):
            obs=decode(witness('target',f'src:{name}',name,v.ravel(),f'{name}:{j}',labels=labels[:keep],source=f'{name}:{j}'))
            body.write(encode(dict(obs,before=obs['after'])))
    refs=[]
    for name in names:
        q=packet('target',f'src:{name}');f=body.read(q);assert f.status=='observed';refs.append(FacetRequest(f.anchor,f.identity,q))
    refs=tuple(refs);spec=RegionSpec('forward','scope','target',1,labels,tuple(r.packet for r in refs));depth=(4,)*d
    basis=PhaseBasis(rng.normal(size=(planes,2*d))*.05,np.zeros(planes));other=PhaseBasis(basis.matrix+.002,basis.bias+.01)
    pos=MixedGroup((AnchorComparison(refs[0],refs[1]),AnchorComparison(refs[2],refs[3])),
                   (AnchorBall(refs[0],d*.23),AnchorBall(refs[1],d*.23)))
    mixed=CompactMixedPlan(spec,pos,refs[4:],depth,mode='joint',max_solver_calls=256)
    rank=PhaseRankPlan(spec,refs[0],refs[4:],basis,depth,k=min(5,n))
    pair=PhasePairPlan(spec,refs[4],basis,other,depth,ratio=(3,2))
    atoms=tuple(ScopedPhaseAtom(f'a{i}',spec,refs[i],basis if i%2 else other,'explicit',depth)for i in range(4))
    multi=MultiScopePhasePlan('explicit',planes,atoms,(('a0',1),('a1',1)),(('a2',1),('a3',1)))
    return body,(mixed,rank,pair,multi)


def run():
    rows=[];stock_read=KnowledgeBody.read;stock_wire=Frame.wire
    for seed in (45011,45017,45023):
        for d in (8,32,64):
            for n,planes in ((12,64),(32,256)):
                b,plans=fixture(seed,d,n,planes);raw=b.dumps();ns=b._owner.namespace
                memo=PreparedGeometryBatch(b,ns);cold=KnowledgeBody.loads(raw)
                fresh_ms=[];hit_ms=[]
                def stock():return execute_current_geometry_batch(b,namespace=ns,plans=plans)
                def prepared():return memo.execute(b,namespace=ns,plans=plans)
                def measured(fun,times):
                    count=[0,0]
                    def read(owner,*a,**kw):count[0]+=1;return stock_read(owner,*a,**kw)
                    def wire(self,*a,**kw):count[1]+=1;return stock_wire(self,*a,**kw)
                    with patch.object(KnowledgeBody,'read',read),patch.object(Frame,'wire',wire):
                        t=perf_counter();x=fun();times.append((perf_counter()-t)*1000.)
                    return x,tuple(count)
                prime_ms=[];x,cprime=measured(prepared,prime_ms);assert x.numeric_computations==4 and x.cached_plans==4
                assert x.batch==execute_current_geometry_batch(cold,namespace=ns,plans=plans)
                for i in range(3):
                    if i%2:a,ca=measured(prepared,hit_ms);z,cz=measured(stock,fresh_ms)
                    else:z,cz=measured(stock,fresh_ms);a,ca=measured(prepared,hit_ms)
                    assert a.batch==z==x.batch and a.numeric_hits==4 and a.numeric_computations==0
                    assert ca==cz==cprime==(z.actual_calls,z.frame_serializations)
                    assert a.batch.actual_source_bytes==z.actual_source_bytes
                    assert a.batch.logical_source_bytes==z.logical_source_bytes
                # Explicit same-value revision of one candidate. Fresh proof
                # and numeric model recompute only affected plans; multi plan
                # references only complete anchors and requalifies.
                obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']=='e004:0')
                b.write(encode(dict(obs,revision=1)),expected_prior=0)
                y=prepared();assert y.batch==stock() and y.numeric_computations==3 and y.numeric_hits==1
                row=dict(seed=seed,facets=d,candidates=n,planes=planes,repeats=3,logical_calls=z.logical_calls,
                    actual_calls=z.actual_calls,frame_serializations=z.frame_serializations,actual_source_bytes=z.actual_source_bytes,
                    logical_source_bytes=z.logical_source_bytes,joint_solver_calls=z.results[0].solver_calls,cache_bytes_proxy=x.cached_bytes_proxy,
                    cold_prepared_ms=prime_ms[0],fresh_median_ms=median(fresh_ms),warm_median_ms=median(hit_ms),
                    revision_hits=y.numeric_hits,revision_computations=y.numeric_computations)
                rows.append(row)
    return dict(rows=rows,exact_warm_plan_results=sum(x['repeats']*4 for x in rows),
                total_timed_fresh_ms=sum(x['fresh_median_ms']for x in rows),total_timed_warm_ms=sum(x['warm_median_ms']for x in rows),
                caveat='18 authored fresh HKB worlds; actual read and Frame.wire counts measured. Three alternating repeats, per-panel medians, cold checks and same-value revision outside timed warm arm. Logical historical operation counts retained unchanged; numeric memo hit executes no numeric solver/ranking/pair/expression. Size proxy is not RSS. No native ticks/authority.')


if __name__=='__main__':print(dumps(run(),indent=2))
