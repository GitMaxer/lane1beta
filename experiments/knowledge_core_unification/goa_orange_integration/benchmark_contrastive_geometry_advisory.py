"""Current external task advisory wire size, cold and source read parity."""
import json,time
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode
from .geometry_advisory import full_batch_numeric_json
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .contrastive_geometry_advisory import issue_contrastive_advisory,verify_contrastive_advisory

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20);raw=b.dumps()
            m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1))
            for kind in ('rank','calibrated'):
                if kind=='rank':
                    proof=m.proof;group=None;result=rank_current_contrastive(b,proof=proof,query=x[0],candidates=y[:4])
                else:
                    ca=calibrate_current_contrastive_set(b,orientation=m.proof,residual=C[12:],mode='rank');proof=ca.proof;group=18
                    result=project_current_contrastive_set(b,proof=proof,query=x[0],candidates=y[:4],query_group=group)
                t=time.perf_counter();v=issue_contrastive_advisory(b,proof=proof,query=x[0],candidates=y[:4],query_group=group);issue=(time.perf_counter()-t)*1000
                t=time.perf_counter();verified=verify_contrastive_advisory(KnowledgeBody.loads(raw),proof=proof,query=x[0],candidates=y[:4],query_group=group,wire=v.wire);verify=(time.perf_counter()-t)*1000
                assert verified==v and b.dumps()==raw
                doc=decode(v.wire,8<<20)
                t=time.perf_counter();full=full_batch_numeric_json((proof,result));serial=(time.perf_counter()-t)*1000
                rows.append(dict(seed=seed,facets=d,kind=kind,wire_bytes=len(v.wire),full_diagnostic_bytes=len(full),declared=len(doc['declared_queries']),source_proofs=len(doc['source_proofs']),
                     actual_reads=doc['actual_source_calls'],actual_source_bytes=doc['actual_source_bytes'],issue_ms=issue,cold_restore_verify_ms=verify,full_serialization_ms=serial))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
