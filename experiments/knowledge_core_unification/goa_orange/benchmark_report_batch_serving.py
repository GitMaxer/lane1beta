"""Current read serving on actual real-source HKB fixture inventories."""
import argparse,json,statistics
from time import perf_counter
from pathlib import Path
from itertools import combinations
from ..hkb.body import KnowledgeBody,_receipt as hkb_receipt
from ..hkb.contract import encode
from .benchmark_report_availability import fixture
from .benchmark_current_report_relation_atlas import same
from .current_report_availability import build_available_report_atlas,project_available_report_relations,direct_available_report_relations
from .current_report_batch_serving import serve_current_report_batches,_CurrentInventory,_receipt,_mode_for_reads
from .current_report_relation_atlas import read_report_endpoint

MODES=('auto','direct','integer','vector','limb','exemplar','factorized','hybrid','dense')

def case(root,meta,scenario,modes=MODES):
    b,req,raw,ix,_,_,mg,n=fixture(root,meta,'admit'if scenario=='fragmented'else'withdraw')
    ns=b._owner.namespace;pairs=tuple(combinations((q.context for q in req),2))
    if scenario=='fragmented':
        r=next(r for r in raw if r['source']in b._active and r['context']==req[0].context)
        x=dict(r);x['source']='conflict:'+r['source'];x['after']={k:[.1,.2,.7]for k in r['after']};b.write(encode(x))
        # Explicit unknown context at a different endpoint.
        for r in raw:
            if r['source']in b._active and r['context']==req[-1].context:b.revoke(hkb_receipt(b._active[r['source']][0]))
    snapshot=b.dumps();a=build_available_report_atlas(b,ns,req,min_groups=mg,adaptive=True);assert a.proof
    allrows=[];prior=direct_available_report_relations(b,ns,req,pairs,min_groups=mg);cpu=[]
    for label,batches in [('single',(pairs[:1],)),('all',(pairs,)),('four_repeated',(pairs,)*4)]:
        keys=batches[0];legacy=direct_available_report_relations(b,ns,req,keys,min_groups=mg);stored=project_available_report_relations(b,a.proof,keys)
        assert all(same(v[2],w[2])for v,w in zip(legacy.results,stored.results,strict=True))
        # One canonical inventory serialization separately measured once,
        # not included in no-transport component arithmetic comparisons.
        wire=serve_current_report_batches(b,ns,req,batches,min_groups=mg,mode='vector',serialize_inventory=True)
        for mode in modes:
            z=serve_current_report_batches(b,ns,req,batches,min_groups=mg,mode=mode)
            assert z.result.status=='reported_pair_batch_only';assert z.result.hkb_calls==legacy.hkb_calls
            assert z.result.raw_source_reads==legacy.raw_source_reads;assert z.result.raw_source_bytes==legacy.raw_source_bytes
            for i,(u,v,x)in enumerate(z.result.results):
                q=legacy.results[i%len(keys)];assert (u,v)==q[:2];assert same(x,q[2])
            allrows.append(dict(seed=meta['seed'],source=meta['source'],target=meta['target'],scenario=scenario,workload=label,mode=mode,actual_mode=z.numeric_mode,observed_records=n,
                exact=len(z.result.results),qualified=sum(x.status=='reported_numeric_candidate_only'for _,_,x in z.result.results),refused=sum(x.status!='reported_numeric_candidate_only'for _,_,x in z.result.results),
                source_calls=z.result.hkb_calls,raw_reads=z.result.raw_source_reads,raw_bytes=z.result.raw_source_bytes,frame_bytes=z.result.frame_bytes,logical_numeric_bytes=z.logical_numeric_bytes,transient_numeric_upper_bytes=z.transient_numeric_upper_bytes,inventory_wire_bytes=wire.inventory_bytes,
                source_ms=z.source_ms,prep_ms=z.preparation_ms,arithmetic_ms=z.arithmetic_ms,receipt_ms=z.receipt_ms,total_ms=z.result.elapsed_ms,
                legacy_single_pass_ms=legacy.elapsed_ms,stored_single_pass_ms=stored.elapsed_ms,stored_storage=a.proof.storage_kind,stored_capsule_bytes=len(a.proof.capsule),wire_prep_ms=wire.preparation_ms,requested_pairs=z.requested_pairs,distinct_pairs=z.distinct_pairs,execution_permitted=False))
    assert b.dumps()==snapshot
    # Matched call-local arithmetic diagnostic: source inventory read once,
    # fresh preparations each trial, no subsequent body mutation/read.
    st=perf_counter();reads={q.context:read_report_endpoint(b,ns,q,allow_unavailable=True)for q in req};read_ms=(perf_counter()-st)*1000
    for workload,work in [('single',pairs[:1]),('all',pairs)]:
        keys=tuple(sorted({x for p in work for x in p}));rr={k:reads[k]for k in keys}
        valid=tuple(p for p in work if all(rr[k].values for k in p))
        oracle={k:prior.results[i][2]for i,k in enumerate(pairs)}
        for mode in modes:
            times=[];prep=[];arith=[];receipt=[]
            for rep in range(5):
                t=perf_counter();inv=_CurrentInventory(rr,_mode_for_reads(rr,work,mg)if mode=='auto'else mode);t1=perf_counter()
                z=inv.means(valid,mg);t2=perf_counter();out=tuple(_receipt(*p,rr,z,mg)for p in work);t3=perf_counter()
                assert all(same(v,oracle[p])for p,v in zip(work,out,strict=True))
                times.append((t3-t)*1000);prep.append((t1-t)*1000);arith.append((t2-t1)*1000);receipt.append((t3-t2)*1000)
            cpu.append(dict(seed=meta['seed'],scenario=scenario,workload=workload,mode=mode,actual_mode=inv.mode,source_read_once_ms=read_ms,exact_checks=5*len(work),cpu_ms=statistics.median(times),prep_ms=statistics.median(prep),arithmetic_ms=statistics.median(arith),receipt_ms=statistics.median(receipt),logical_numeric_bytes=inv.bytes,transient_numeric_upper_bytes=inv.transient))
    # Fresh source revision, same typed role/time; no reuse of prior current
    # numerical inventory. Unaffected pairs remain receipt-identical.
    r=next(r for r in raw if r['source']in b._active and r['context']==req[1].context)
    rr=dict(r);rr['revision']=1;rr['after']={k:[.95*y+.05/3 for y in v]for k,v in rr['after'].items()};b.write(encode(rr),expected_prior=0)
    z=serve_current_report_batches(b,ns,req,(pairs,),min_groups=mg,mode='vector')
    d=direct_available_report_relations(b,ns,req,pairs,min_groups=mg);stale=project_available_report_relations(b,a.proof,pairs)
    assert all(same(v[2],w[2])for v,w in zip(z.result.results,d.results,strict=True))
    unchanged=0;refused=0
    for v,w,q in zip(z.result.results,prior.results,stale.results,strict=True):
        if r['context']not in v[:2]:assert same(v[2],w[2]);unchanged+=1
        else:assert q[2].status=='stale_endpoint_receipt';refused+=1
    return allrows,cpu,dict(seed=meta['seed'],scenario=scenario,exact=len(pairs),unrelated=unchanged,stale_refusals=refused)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);p.add_argument('--modes',nargs='+',choices=(*MODES,'mask'),default=MODES);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[];cpu=[];revisions=[];seen=set()
    for c in m['cases']:
        if c['seed']in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for scenario in ('actual','fragmented'):
            r,cpu_rows,v=case(a.shards,c,scenario,a.modes);rows.extend(r);cpu.extend(cpu_rows);revisions.append(v)
        print(c['seed'],c['source'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.current-report-batch-serving.v1',manifest=m,rows=rows,cpu=cpu,revisions=revisions),sort_keys=True,allow_nan=False))
