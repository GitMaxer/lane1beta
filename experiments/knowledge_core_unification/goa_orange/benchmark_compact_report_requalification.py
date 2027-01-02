"""Compact numerical requalification manifest, same current raw-source reads."""
import argparse,json
from pathlib import Path
from time import perf_counter
from itertools import combinations
from ..hkb.body import KnowledgeBody
from ..hkb.contract import encode
from .benchmark_current_report_relation_atlas import fixture,same,MODES
from .current_report_relation_atlas import build_current_report_atlas,compact_report_proof,compact_manifest,proof_manifest,project_current_report_relations,project_compact_current_report_relations

def case(root,meta,mode):
    b,req,raw,mg,_,_,_=fixture(root,meta,mode);ns=b._owner.namespace;a=build_current_report_atlas(b,ns,req,min_groups=mg);assert a.status=='reported_atlas_only';t=perf_counter();p=compact_report_proof(a.proof);packms=1000*(perf_counter()-t);pairs=tuple(combinations((q.context for q in req),2))
    full=project_current_report_relations(b,a.proof,pairs);compact=project_compact_current_report_relations(b,p,pairs);assert all(same(v[2],w[2])for v,w in zip(full.results,compact.results,strict=True))
    cold=project_compact_current_report_relations(KnowledgeBody.loads(b.dumps()),p,pairs);assert all(same(v[2],w[2])for v,w in zip(full.results,cold.results,strict=True))
    assert (full.hkb_calls,full.raw_source_reads,full.raw_source_bytes,full.frame_bytes)==(compact.hkb_calls,compact.raw_source_reads,compact.raw_source_bytes,compact.frame_bytes)
    change=json.loads(raw[0]);ctx=change['context'];change['revision']=1;b.write(encode(change),expected_prior=0);z=project_compact_current_report_relations(b,p,pairs);stale=unaffected=0
    for (a0,b0,v),(_,_,w)in zip(full.results,z.results,strict=True):
        if ctx in (a0,b0):assert w.status=='stale_endpoint_receipt';stale+=1
        else:assert same(v,w);unaffected+=1
    return dict(seed=meta['seed'],source=meta['source'],mode=mode,pairs=len(pairs),exact_pairs=len(pairs),cold_exact_pairs=len(pairs),revision_stale_pairs=stale,revision_unaffected_pairs=unaffected,full_manifest_bytes=len(proof_manifest(a.proof)),compact_manifest_bytes=len(compact_manifest(p)),capsule_bytes=len(p.capsule),full_ms=full.elapsed_ms,compact_ms=compact.elapsed_ms,cold_ms=cold.elapsed_ms,pack_ms=packms,full_calls=full.hkb_calls,compact_calls=compact.hkb_calls,raw_reads=compact.raw_source_reads,raw_bytes=compact.raw_source_bytes,frame_bytes=compact.frame_bytes,execution_permitted=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=Path,required=True);a=p.parse_args();m=json.loads((a.shards/'manifest.json').read_bytes());rows=[];seen=set()
    for c in m['cases']:
        if c['seed']in seen:continue
        if 'outer_sha'in m and c['source']!=('phone'if len(seen)%2==0 else'watch'):continue
        seen.add(c['seed'])
        for mode in MODES:rows.append(case(a.shards,c,mode))
    print(json.dumps(dict(version='goa.compact-report-requalification.v1',manifest=m,rows=rows),sort_keys=True,allow_nan=False))
