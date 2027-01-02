"""G57 exact result parity and source/pure metadata work, paired current HKB."""
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch
from ..hkb.body import Frame
from ..hkb.contract import Query
from .role_batch_fixture import world_batch
from .role_refinement_batch import RoleBatchRequest,refine_role_batch

def diagnostic(body,namespace,requests,engine):
    qparse=Query.parse;fw=Frame.wire;count=[0,0]
    def parse(p):count[0]+=1;return qparse(p)
    def wire(self):count[1]+=1;return fw(self)
    with patch.object(Query,'parse',parse),patch.object(Frame,'wire',wire):
        result=refine_role_batch(body,namespace=namespace,requests=requests,engine=engine)
    return result,tuple(count)

def metadata_proxy(requests,r):
    raw={p for req in requests for b in req.blocks for p in (*b.spec.packets,b.query.packet,*(z.packet for z in b.candidates))}
    canonical={Query.parse(p).wire()for p in raw};roles=0
    for p in canonical:
        q=Query.parse(p);o=q.orientations[0];roles+=sum(len(s.encode())for s in (q.scope,q.context,o.predicate,o.from_role,o.identity,o.to_role))+8
    # Raw bytes already exist in input. Canonical and metadata logical
    # byte proxy excludes Python dict/Query overhead and actual Frames.
    return dict(raw_keys=len(raw),raw_input_bytes=sum(map(len,raw)),canonical_records=len(canonical),canonical_bytes=sum(map(len,canonical)),packet_sha_bytes=64*len(canonical),role_logical_bytes=roles,actual_frame_metadata_digest_length_bytes=r.actual_calls*(64+8))

def run():
    rows=[]
    for seed in (23021,23027,23029):
        for n in (8,32):
            for nq in (1,4,8,16):
                b,z,_=world_batch(seed,n,nq);ns=b._owner.namespace;before=b.dumps();budget=3*(n+1)
                for policy in ('fixed','best_first'):
                    requests=tuple(RoleBatchRequest(x,budget,policy)for x in z)
                    timings={'reference':[],'prepared_union':[]}
                    for rep in range(2):
                        outputs={}
                        for engine in (('reference','prepared_union')if (rep+seed+n+nq)%2 else ('prepared_union','reference')):
                            start=perf_counter();r=refine_role_batch(b,namespace=ns,requests=requests,engine=engine);timings[engine].append((perf_counter()-start)*1000);outputs[engine]=r
                        assert outputs['reference']==outputs['prepared_union']
                    a,ca=diagnostic(b,ns,requests,'reference');c,cc=diagnostic(b,ns,requests,'prepared_union')
                    assert a==c==outputs['reference']and b.dumps()==before
                    rows.append(dict(seed=seed,n=n,queries=nq,policy=policy,exact_repeats=3,logical_calls=a.logical_calls,actual_calls=a.actual_calls,actual_bytes=a.actual_receipt_bytes,reference_parse=ca[0],prepared_parse=cc[0],reference_wire=ca[1],prepared_wire=cc[1],reference_ms=median(timings['reference']),prepared_ms=median(timings['prepared_union']),**metadata_proxy(requests,a)))
    summary={}
    for nq in (1,4,8,16):
        for pol in ('fixed','best_first'):
            rr=[r for r in rows if r['queries']==nq and r['policy']==pol]
            summary[f'{nq}/{pol}']=dict(panels=len(rr),**{k:sum(r[k]for r in rr)for k in ('exact_repeats','actual_calls','logical_calls','reference_parse','prepared_parse','reference_wire','prepared_wire')},median_speed=median(r['reference_ms']/r['prepared_ms']for r in rr),wins=sum(r['reference_ms']>r['prepared_ms']for r in rr),max_canonical_bytes=max(r['canonical_bytes']for r in rr),max_actual_frame_metadata_digest_length_bytes=max(r['actual_frame_metadata_digest_length_bytes']for r in rr))
    return dict(caveat='Paired wall times on shared host; diagnostic Query.parse and Frame.wire counts measured in separate exact-equivalent invocations, not included in timing. Logical metadata byte proxy excludes Python objects/dicts and actual frame retention, not RSS. No changing source checks, per-plan evidence, logical/actual counters or authority.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
