"""Actual HKB explicit prefix transcript vs repeated fresh receipt calls."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .quantized_facet_wire import issue_current_precision,verify_current_precision_wire,receipt_wire
from .progressive_facet_wire import issue_progressive_receipt,verify_progressive_receipt

def run():
    rows=[]
    for seed in (24401,24407,24413):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g72-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[]
            for k in names:
                p=rng.dirichlet([1,1,1],size=d);point=p@_SIMPLEX
                for g in range(2):b.write(witness('target',f'src:{k}',k,point.ravel(),f'{k}:{g}',labels=LABELS[:d],source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for count in (2,4,8):
                levels=tuple(tuple([i+1]*d)for i in range(count))
                out=dict(seed=seed,facets=d,prefixes=count,n=0,separate_wire_bytes=0,shared_wire_bytes=0,separate_source_bytes=0,shared_source_bytes=0,separate_source_calls=0,shared_source_calls=0,separate_ms=0.,shared_ms=0.)
                for request in refs:
                    t=perf_counter();sep=tuple(issue_current_precision(b,namespace=b._owner.namespace,spec=s,request=request,bits=k)for k in levels)
                    wires=tuple(receipt_wire(r)for r in sep);sepverify=tuple(verify_current_precision_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=w)for w in wires)
                    out['separate_ms']+=(perf_counter()-t)*1000
                    t=perf_counter();one=issue_progressive_receipt(b,namespace=b._owner.namespace,spec=s,request=request,levels=levels)
                    verify=verify_progressive_receipt(cold,namespace=b._owner.namespace,spec=s,request=request,wire=one.wire)
                    out['shared_ms']+=(perf_counter()-t)*1000
                    assert one.receipts==sep and verify[1]==one and tuple(x[1]for x in sepverify)==sep and b.dumps()==raw
                    out['n']+=1;out['separate_wire_bytes']+=sum(map(len,wires));out['shared_wire_bytes']+=len(one.wire)
                    out['separate_source_bytes']+=sum(r.source_bytes+v[1].source_bytes for r,v in zip(sep,sepverify));out['shared_source_bytes']+=one.source_bytes+verify[1].source_bytes
                    out['separate_source_calls']+=sum(r.source_calls+v[1].source_calls for r,v in zip(sep,sepverify));out['shared_source_calls']+=one.source_calls+verify[1].source_calls
                rows.append(out)
    return dict(rows=rows,caveat='Actual HKB current calls and exact canonical prefix receipts, generated observations, serialized read-only source scope. Source reads reduced only vs repeated individual prefix issuance/revalidation, not one full frame read; no native authority.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
