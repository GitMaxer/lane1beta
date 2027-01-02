"""Actual fixed-group advisory and current calibrated union parity/timing."""
import json,time,statistics
from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode
from .geometry_advisory import full_batch_numeric_json
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .batch_current_contrastive_set import CalibratedSetRequest,batch_project_current_contrastive_set
from .contrastive_geometry_advisory import issue_contrastive_advisory,verify_contrastive_advisory

def measured(fn):
    t=time.perf_counter();v=fn();return v,(time.perf_counter()-t)*1000

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20);raw=b.dumps()
            m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
            r=rank_current_contrastive(b,proof=m,query=x[0],candidates=y[:4])
            rawwire,raw_ms=measured(lambda:issue_contrastive_advisory(b,proof=m,query=x[0],candidates=y[:4]))
            doc0=decode(rawwire.wire,8<<20)
            raw_full=len(full_batch_numeric_json((m,r)))
            times={a:{k:[]for k in ('calibrate','project','batch','advisory','cold_verify')}for a in ('legacy','union')}
            outputs={}
            for rep in range(2):
                for engine in ('legacy','union')if rep==0 else('union','legacy'):
                    cal,ms=measured(lambda:calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine=engine));times[engine]['calibrate'].append(ms);proof=cal.proof
                    q=dict(proof=proof,query=x[0],candidates=y[:4],query_group=18)
                    val,ms=measured(lambda:project_current_contrastive_set(b,**q,engine=engine));times[engine]['project'].append(ms)
                    requests=tuple(CalibratedSetRequest(z,y[:4],18)for z in x[:4])
                    batch,ms=measured(lambda:batch_project_current_contrastive_set(b,proof=proof,requests=requests,engine=engine));times[engine]['batch'].append(ms)
                    wire,ms=measured(lambda:issue_contrastive_advisory(b,**q,engine=engine));times[engine]['advisory'].append(ms)
                    ver,ms=measured(lambda:verify_contrastive_advisory(KnowledgeBody.loads(raw),**q,wire=wire.wire,engine='union'if engine=='legacy'else'legacy'));times[engine]['cold_verify'].append(ms)
                    assert ver==wire and b.dumps()==raw
                    outputs[engine]=(cal,val,batch,wire,ver)
                assert outputs['legacy']==outputs['union']
            cal,val,batch,wire,ver=outputs['union'];doc=decode(wire.wire,8<<20)
            rows.append(dict(seed=seed,facets=d,raw_wire_bytes=len(rawwire.wire),raw_diagnostic_bytes=raw_full,raw_calls=doc0['actual_source_calls'],raw_proofs=len(doc0['source_proofs']),raw_issue_ms=raw_ms,
                 calibrated_wire_bytes=len(wire.wire),calibrated_diagnostic_bytes=len(full_batch_numeric_json((cal.proof,val))),calibrated_source_proofs=len(doc['source_proofs']),query_group=doc['query_group'],projection_binding=doc['projection_binding'],
                 calls=dict(calibrate=cal.source_calls,project=val.source_calls,batch=batch.source_calls,advisory=doc['actual_source_calls']),bytes=dict(calibrate=cal.source_bytes,project=val.source_bytes,batch=batch.source_bytes,advisory=doc['actual_source_bytes']),
                 ms={k:{a:statistics.median(v)for a,v in t.items()}for k,t in times.items()},exact_operations=10))
            print(seed,d,file=__import__('sys').stderr,flush=True)
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
