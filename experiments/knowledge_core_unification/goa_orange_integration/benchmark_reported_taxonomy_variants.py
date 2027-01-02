"""Actual official GTDB reported classification variants, no truth upgrade."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
from ..hkb.body import KnowledgeBody
from .benchmark_taxonomy_dependency import load_metadata,lineage,ident,event,query,GTDB_SHA,META_SHA,GROUP
from .reported_variant_atlas import current_reported_variants

def run(meta,tax):
    rows=load_metadata(meta,tax);rng=np.random.default_rng(26501);summary={}
    for rank,symbol in (('phylum','p'),('family','f'),('genus','g')):
        cases=[]
        for r in rows:
            a=lineage(r['gtdb_taxonomy']).get(symbol);b=lineage(r['ncbi_taxonomy']).get(symbol)
            if a and b:cases.append((r['accession'],a,b))
        same=[x for x in cases if x[1]==x[2]];different=[x for x in cases if x[1]!=x[2]]
        samples=[same[i]for i in rng.permutation(len(same))[:24]]+[different[i]for i in rng.permutation(len(different))[:24]]
        counts=Counter();bytes_=0
        for acc,a,b in samples:
            subject='genome:'+acc;ns='tax-variants:'+hashlib.sha256((acc+rank).encode()).hexdigest()[:16]
            owner=KnowledgeBody(ns,tuple(sorted({subject,ident(a),ident(b)})),{'assigned_'+rank:('genome','taxon')})
            owner.write(event(subject,a,'view-a',220,'view-a','edge-a',rank));owner.write(event(subject,b,'view-b',220,'view-b','edge-b',rank))
            owner.write(event(subject,a,'diagnostic-collapse',0,'a:collapsed','collapsed',rank));owner.write(event(subject,b,'diagnostic-collapse',0,'b:collapsed','collapsed',rank))
            # Deliberately erase context at the event identifier only: HKB
            # conflict retains both views, reported match marker preserves
            # which original context was asked. This is diagnostic only.
            owner.write(event(subject,a,'same-event-a',220,'a:same-event','shared-id',rank));owner.write(event(subject,b,'same-event-b',220,'b:same-event','shared-id',rank))
            raw=owner.dumps()
            for ctx,t in (('view-a',220),('view-b',220),('diagnostic-collapse',0),('same-event-a',220)):
                out=current_reported_variants(owner,namespace=ns,packet=query(subject,ctx,t,rank),dependency_map=((GROUP,'shared-dependency'),));bytes_+=out.source_bytes
                assert out.status=='current_reported_variants_only' and not out.execution_permitted and not out.source_authenticated and owner.dumps()==raw
                actual={v.right for v in out.variants}
                exp={ident(a)}if ctx=='view-a'else {ident(b)}if ctx=='view-b'else {ident(a),ident(b)}
                assert actual==exp and all(v.declared_clusters==('shared-dependency',)for v in out.variants)
                if ctx.startswith('view-'):assert out.source_status=='insufficient_evidence' and len(out.variants)==1
                elif ctx=='diagnostic-collapse':assert out.source_status==('conflict'if a!=b else 'insufficient_evidence')
                else:assert out.source_status=='conflict' and len(out.variants)==2 and sum(v.matches_query for v in out.variants)==1
                counts['queries']+=1;counts['variants']+=len(out.variants);counts['pin_reports']+=sum(len(v.pins)for v in out.variants);counts['match_flags']+=sum(v.matches_query for v in out.variants);counts[out.source_status]+=1
        summary[rank]=dict(cases=len(samples),source_bytes=bytes_,**counts)
    return dict(gtdb_metadata_sha=META_SHA,gtdb_taxonomy_sha=GTDB_SHA,summary=summary,caveat='Actual GTDB R220 metadata columns, same dependency, ephemeral HKB reported source variants only. Separate taxonomy contexts and diagnostic erased-context/event conflict. No verified observation or source authority from report, no graph/native or scientific classification error claim.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);p.add_argument('--taxonomy',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.metadata,a.taxonomy),indent=2))
