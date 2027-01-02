"""Actual heterogeneous HKB batch advisory vs complete numeric serialization."""
import json
from time import perf_counter
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..goa_orange_integration_review.test_current_geometry_batch_pool_review import fixture
from .current_geometry_batch import PhasePairPlan,MultiScopePhasePlan,execute_current_geometry_batch
from .current_phase_image import PhaseBasis
from .multi_scope_phase_expression import ScopedPhaseAtom
from .geometry_advisory import issue_geometry_advisory,verify_geometry_advisory,full_batch_numeric_json
from ..hkb.contract import decode

def run():
    rows=[]
    for seed in (26601,26603,26609):
        b,s,r,t,u,_,m,f,rev=fixture(seed);raw=b.dumps();ns=b._owner.namespace;cold=KnowledgeBody.loads(raw)
        rng=np.random.default_rng(seed)
        for planes in (8,32,128,256):
            basis=PhaseBasis(rng.normal(size=(planes,4))*.1,np.zeros(planes))
            for depth in (3,8,16):
                mp=replace(m,mode='independent',precision=(depth,depth));fp=replace(f,basis=basis,depths=(depth,depth));rp=replace(rev,basis=basis,depths=(depth,depth))
                pair=PhasePairPlan(s,r[0],basis,basis,(depth,depth),ratio=(1,2))
                a=ScopedPhaseAtom('q',s,r[0],basis,'explicit',(depth,depth));c=ScopedPhaseAtom('c',t,u[0],basis,'explicit',(depth,depth));ctx=ScopedPhaseAtom('ctx',s,r[2],basis,'explicit',(depth,depth))
                alias=replace(ctx,name='alias',request=replace(ctx.request,packet=b' '+ctx.request.packet+b' '))
                multi=MultiScopePhasePlan('explicit',planes,(a,c,ctx,alias),(('q',1),('ctx',1)),(('c',1),('alias',1)))
                plans=(mp,fp,pair,multi,rp)
                start=perf_counter();adv=issue_geometry_advisory(b,namespace=ns,plans=plans);issue_ms=(perf_counter()-start)*1000
                start=perf_counter();re=verify_geometry_advisory(cold,namespace=ns,plans=plans,wire=adv.wire);verify_ms=(perf_counter()-start)*1000
                start=perf_counter();full=full_batch_numeric_json(adv.batch);full_serial_ms=(perf_counter()-start)*1000
                assert re==adv and execute_current_geometry_batch(b,namespace=ns,plans=plans)==adv.batch and b.dumps()==raw and not adv.execution_permitted
                doc=decode(adv.wire)
                rows.append(dict(seed=seed,planes=planes,depth=depth,advisory_bytes=len(adv.wire),full_numeric_json_bytes=len(full),declared_query_count=len(doc['declared_queries']),source_proof_count=len(doc['source_proofs']),
                    actual_reads=adv.batch.actual_calls,actual_source_bytes=adv.batch.actual_source_bytes,cold_reads=re.batch.actual_calls,issue_ms=issue_ms,verify_ms=verify_ms,full_serial_ms=full_serial_ms))
    return dict(rows=rows,caveat='Actual typed HKB heterogeneous batch, constructed observations, summary vs full numeric JSON. Receiver recomputes exact current result. No native handoff or execution; metadata may dominate small geometry.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
