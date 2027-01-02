"""Actual HKB typed sphere-facet receipts; equal logical bits."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .quantized_facet_wire import issue_current_precision,verify_current_precision_wire,receipt_wire
from .triangular_facet_wire import issue_current_triangle,verify_current_triangle_wire,triangle_receipt_wire

def run():
    rows=[]
    for seed in (24621,24623,24629):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g74-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[]
            for k in names:
                p=rng.dirichlet([1,1,1],size=d);point=p@_SIMPLEX
                for g in range(2):b.write(witness('target',f'src:{k}',k,point.ravel(),f'{k}:{g}',labels=LABELS[:d],source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for bit in (2,4,8):
                out=dict(seed=seed,facets=d,box_bits=bit,triangle_depth=3*bit//2,n=0,logical_bits=0,box_coord=0,triangle_coord=0,box_wire=0,triangle_wire=0,source_bytes=0,source_calls_per_arm=0,box_ms=0.,triangle_ms=0.)
                for request in refs:
                    t=perf_counter();a=issue_current_precision(b,namespace=b._owner.namespace,spec=s,request=request,bits=np.full(d,bit));aw=receipt_wire(a);av=verify_current_precision_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=aw);out['box_ms']+=(perf_counter()-t)*1000
                    t=perf_counter();x=issue_current_triangle(b,namespace=b._owner.namespace,spec=s,request=request,depths=np.full(d,3*bit//2));xw=triangle_receipt_wire(x);xv=verify_current_triangle_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=xw);out['triangle_ms']+=(perf_counter()-t)*1000
                    assert av[1]==a and xv[1]==x and a.source==x.source and a.logical_bits==x.logical_bits and a.source_bytes==x.source_bytes and b.dumps()==raw
                    out['n']+=1;out['logical_bits']+=a.logical_bits;out['box_coord']+=a.coordinate_wire_bytes;out['triangle_coord']+=x.coordinate_wire_bytes;out['box_wire']+=len(aw);out['triangle_wire']+=len(xw);out['source_bytes']+=a.source_bytes+av[1].source_bytes;out['source_calls_per_arm']+=a.source_calls+av[1].source_calls
                rows.append(out)
    return dict(rows=rows,caveat='Actual HKB sources, generated observations, exact current qualification and cold packet verification. Equal logical bits, no source read or native saving versus box. External G73 quality is separate.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
