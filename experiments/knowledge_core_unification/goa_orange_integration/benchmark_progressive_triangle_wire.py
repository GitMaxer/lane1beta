"""Actual source current progressive intrinsic path vs repeated and prepared box."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .triangular_facet_wire import issue_current_triangle,verify_current_triangle_wire,triangle_receipt_wire
from .progressive_triangle_wire import issue_progressive_triangle,verify_progressive_triangle_wire
from .prepared_progressive_facet_wire import issue_prepared_progressive_receipt,verify_prepared_progressive_receipt

def run():
    rows=[]
    for seed in (25021,25023,25031):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g78-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[]
            for k in names:
                p=rng.dirichlet([1,1,1],size=d);point=p@_SIMPLEX
                for g in range(2):b.write(witness('target',f'src:{k}',k,point.ravel(),f'{k}:{g}',labels=LABELS[:d],source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for count in (2,4,8):
                step=3 if count<8 else 2
                levels=tuple(tuple([step*(i+1)]*d)for i in range(count))
                boxlevels=tuple(tuple([2*(i+1)]*d)for i in range(count))if count<8 else None
                out=dict(seed=seed,facets=d,prefixes=count,n=0,logical_final_bits=2*step*count*d,repeated_wire_bytes=0,shared_wire_bytes=0,path_stream_bytes=0,repeated_coordinate_bytes=0,repeated_source_calls=0,shared_source_calls=0,repeated_source_bytes=0,shared_source_bytes=0,repeated_ms=0.,shared_ms=0.,box_wire_bytes=0,box_coordinate_bytes=0,box_source_calls=0,box_source_bytes=0,box_ms=0.)
                for i,request in enumerate(refs):
                    def repeated():
                        t=perf_counter();sep=tuple(issue_current_triangle(b,namespace=b._owner.namespace,spec=s,request=request,depths=k,engine='vectorized')for k in levels)
                        wires=tuple(triangle_receipt_wire(r,engine='vectorized')for r in sep);verify=tuple(verify_current_triangle_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=w,engine='vectorized')for w in wires)
                        out['repeated_ms']+=(perf_counter()-t)*1000
                        return sep,wires,verify
                    def shared():
                        t=perf_counter();one=issue_progressive_triangle(b,namespace=b._owner.namespace,spec=s,request=request,levels=levels)
                        verify=verify_progressive_triangle_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=one.wire)
                        out['shared_ms']+=(perf_counter()-t)*1000
                        return one,verify
                    if i%2:one,v=shared();sep,wires,sv=repeated()
                    else:sep,wires,sv=repeated();one,v=shared()
                    assert one.receipts==sep and v[1]==one and tuple(x[1]for x in sv)==sep and b.dumps()==raw
                    out['n']+=1;out['repeated_wire_bytes']+=sum(map(len,wires));out['shared_wire_bytes']+=len(one.wire);out['path_stream_bytes']+=len(one.path_stream);out['repeated_coordinate_bytes']+=one.repeated_coordinate_wire_bytes
                    out['repeated_source_calls']+=2*count;out['shared_source_calls']+=2;out['repeated_source_bytes']+=sum(r.source_bytes+vv[1].source_bytes for r,vv in zip(sep,sv));out['shared_source_bytes']+=one.source_bytes+v[1].source_bytes
                    if boxlevels:
                        t=perf_counter();br=issue_prepared_progressive_receipt(b,namespace=b._owner.namespace,spec=s,request=request,levels=boxlevels)
                        bv=verify_prepared_progressive_receipt(cold,namespace=b._owner.namespace,spec=s,request=request,wire=br.wire);out['box_ms']+=(perf_counter()-t)*1000
                        assert br==bv[1] and tuple(r.logical_bits for r in br.receipts)==tuple(r.logical_bits for r in one.receipts) and tuple(r.source for r in br.receipts)==tuple(r.source for r in one.receipts)
                        out['box_wire_bytes']+=len(br.wire);out['box_coordinate_bytes']+=br.coordinate_wire_bytes;out['box_source_calls']+=2;out['box_source_bytes']+=br.source_bytes+bv[1].source_bytes
                rows.append(out)
    return dict(rows=rows,caveat='Actual typed HKB source-current, controlled generated observations, exact G74 constituent/receipts. Equal staged logical bits for 2/4 prefix vs prepared N35 box, 8 triangle-only. No source-read saving vs prepared box or single retrieval, no native effect.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
