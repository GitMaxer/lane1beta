"""Actual HKB mixed pair/rank/atlas/phase-expression frame pool benchmark."""
import json
from dataclasses import replace
from statistics import median
from time import perf_counter
from unittest.mock import patch
import numpy as np
from ..hkb.body import KnowledgeBody,Frame
from ..goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture,compact,rank
from .current_geometry_batch import PhasePairPlan,MultiScopePhasePlan,execute_current_geometry_batch
from .current_phase_image import PhaseBasis,issue_current_phase_pair
from .multi_scope_phase_expression import ScopedPhaseAtom,issue_multi_scope_phase_expression


def run():
    rows=[];stock_read=KnowledgeBody.read;stock_wire=Frame.wire
    for seed in (44111,44117,44123):
        b,s,r,t,u,_,m,f,rev=fixture(seed);raw=b.dumps();ns=b._owner.namespace;cold=KnowledgeBody.loads(raw)
        rng=np.random.default_rng(seed)
        for planes in (8,32,128,256):
            basis=PhaseBasis(rng.normal(size=(planes,4))*.1,np.zeros(planes))
            for depth in (3,8,16):
                mp=replace(m,mode='independent',precision=(depth,depth));fp=replace(f,basis=basis,depths=(depth,depth))
                rp=replace(rev,basis=basis,depths=(depth,depth))
                pair=PhasePairPlan(s,r[0],basis,basis,(depth,depth),ratio=(1,2))
                a=ScopedPhaseAtom('q',s,r[0],basis,'explicit',(depth,depth))
                c=ScopedPhaseAtom('c',t,u[0],basis,'explicit',(depth,depth))
                ctx=ScopedPhaseAtom('ctx',s,r[2],basis,'explicit',(depth,depth))
                alias=replace(ctx,name='alias',request=replace(ctx.request,packet=b' '+ctx.request.packet+b'\n'))
                other=replace(a,name='other',spec=replace(s,key='different-chart'))
                multi=MultiScopePhasePlan('explicit',planes,(a,c,ctx,alias,other),
                            (('q',1),('ctx',1),('other',1)),(('c',1),('alias',1),('other',1)))
                plans=(mp,fp,pair,multi,rp);serial_ms=[];pool_ms=[]
                def serial():
                    return (compact(b,mp),rank(b,fp),issue_current_phase_pair(b,namespace=ns,spec=s,request=r[0],
                        basis_a=basis,basis_b=basis,depths=(depth,depth),ratio=(1,2)),
                        issue_multi_scope_phase_expression(b,namespace=ns,convention=multi.convention,planes=planes,atoms=multi.atoms,
                            query_terms=multi.query_terms,candidate_terms=multi.candidate_terms),rank(b,rp))
                def pooled():return execute_current_geometry_batch(b,namespace=ns,plans=plans)
                def measured(fun,times):
                    count=[0,0]
                    def read(owner,*a,**kw):count[0]+=1;return stock_read(owner,*a,**kw)
                    def wire(self,*a,**kw):count[1]+=1;return stock_wire(self,*a,**kw)
                    with patch.object(KnowledgeBody,'read',read),patch.object(Frame,'wire',wire):
                        start=perf_counter();out=fun();times.append((perf_counter()-start)*1000)
                    return out,tuple(count)
                counts=[]
                for j in range(3):
                    if j%2==0:a,ca=measured(serial,serial_ms);z,cz=measured(pooled,pool_ms)
                    else:z,cz=measured(pooled,pool_ms);a,ca=measured(serial,serial_ms)
                    assert z.results==a and z.logical_calls==ca[0] and z.actual_calls==cz[0] and z.frame_serializations==cz[1]
                    assert z.logical_source_bytes==sum(x.source_bytes for x in a)
                    assert b.dumps()==raw and cold.dumps()==raw and execute_current_geometry_batch(cold,namespace=ns,plans=plans)==z
                    counts.append((ca,cz))
                assert len(set(counts))==1
                rows.append(dict(seed=seed,planes=planes,depth=depth,repeats=3,
                    serial_calls=ca[0],actual_calls=cz[0],serial_frame_serializations=ca[1],pooled_frame_serializations=cz[1],
                    logical_source_bytes=z.logical_source_bytes,actual_source_bytes=z.actual_source_bytes,
                    serial_median_ms=median(serial_ms),pool_median_ms=median(pool_ms)))
    return dict(rows=rows,exact_individual_plan_results=sum(x['repeats']*5 for x in rows),
                caveat='3 authored HKB worlds; actual same source reads and Frame.wire calls counted in each arm, alternating order. Cold exact comparisons extra outside timed region. No native ticks or execution authority; same per-plan numerical geometry.')


if __name__=='__main__':print(json.dumps(run(),indent=2))
