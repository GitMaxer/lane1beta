"""Actual typed HKB source receipts over generated coordinate observations."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .quantized_facet_wire import issue_current_precision,verify_current_precision_wire,receipt_wire,receipt_metadata

def run():
    rows=[]
    for seed in (24221,24223,24229):
        rng=np.random.default_rng(seed)
        for d in (2,9,24,64):
            # Current HKB contract may have fewer than 64 named facets.
            if d>len(LABELS):continue
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g70-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[]
            for k in names:
                p=rng.dirichlet([1,1,1],size=d);point=p@_SIMPLEX
                for g in range(2):b.write(witness('target',f'src:{k}',k,point.ravel(),f'{k}:{g}',labels=LABELS[:d],source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for prec in (1,2,4,8):
                out=dict(seed=seed,facets=d,precision=prec,n=0,coord_bytes=0,logical_bits=0,whole_wire_bytes=0,fp32_numeric_bytes=0,fp32_same_metadata_lower_bytes=0,fp64_numeric_bytes=0,source_bytes=0,source_calls=0,issue_ms=0.,verify_ms=0.)
                for request in refs:
                    t=perf_counter();a=issue_current_precision(b,namespace=b._owner.namespace,spec=s,request=request,bits=np.full(d,prec));out['issue_ms']+=(perf_counter()-t)*1000
                    wire=receipt_wire(a)
                    t=perf_counter();v=verify_current_precision_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=wire);out['verify_ms']+=(perf_counter()-t)*1000
                    assert v is not None and v[1]==a and b.dumps()==raw
                    out['n']+=1;out['coord_bytes']+=a.coordinate_wire_bytes;out['logical_bits']+=a.logical_bits;out['whole_wire_bytes']+=len(wire);out['fp32_numeric_bytes']+=d*3*4;out['fp64_numeric_bytes']+=d*3*8;out['fp32_same_metadata_lower_bytes']+=8+len(receipt_metadata(a))+d*3*4;out['source_bytes']+=a.source_bytes+v[1].source_bytes;out['source_calls']+=a.source_calls+v[1].source_calls
                rows.append(out)
    return dict(rows=rows,caveat='Actual HKB typed source reads with generated observations and fresh cold receiver. FP32 comparison uses identical provenance byte count plus numeric array, no metadata for raw float32. Not a current source-read or native saving.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
