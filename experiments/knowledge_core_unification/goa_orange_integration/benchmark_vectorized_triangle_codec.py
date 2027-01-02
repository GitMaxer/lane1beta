"""Scalar/vector exact packet and current-source receipt parity."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire,decode_triangle_wire,issue_current_triangle,verify_current_triangle_wire,triangle_receipt_wire

def run():
    rows=[];local=[]
    for seed in (24821,24823,24829):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g76-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[]
            for k in names:
                p=rng.dirichlet([1,1,1],size=d);point=p@_SIMPLEX
                for g in range(2):b.write(witness('target',f'src:{k}',k,point.ravel(),f'{k}:{g}',labels=LABELS[:d],source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for depth in (3,6,12,16):
                out=dict(seed=seed,facets=d,depth=depth,n=0,source_bytes=0,source_calls_per_arm=0,scalar_ms=0.,vectorized_ms=0.)
                for i,request in enumerate(refs):
                    results={}
                    for engine in ('scalar','vectorized')if i%2==0 else ('vectorized','scalar'):
                        t=perf_counter();a=issue_current_triangle(b,namespace=b._owner.namespace,spec=s,request=request,depths=np.full(d,depth),engine=engine)
                        wire=triangle_receipt_wire(a,engine=engine);v=verify_current_triangle_wire(cold,namespace=b._owner.namespace,spec=s,request=request,wire=wire,engine=engine);out[engine+'_ms']+=(perf_counter()-t)*1000
                        results[engine]=(a,wire,v[1])
                    assert results['scalar']==results['vectorized'] and b.dumps()==raw
                    a=results['scalar'][0];out['n']+=1;out['source_calls_per_arm']+=2;out['source_bytes']+=2*a.source_bytes
                rows.append(out)
                out=dict(seed=seed,facets=d,depth=depth,n=0,scalar_ms=0.,vectorized_ms=0.)
                for i in range(64):
                    p=rng.dirichlet([1,1,1],size=d);p[0]=[.5,.5,0.]
                    k=np.full(d,depth) if i%2 else rng.integers(0,depth+1,size=d)
                    res={}
                    for engine in ('scalar','vectorized')if i%2==0 else ('vectorized','scalar'):
                        t=perf_counter();e=triangular_envelope(p,k,engine=engine);wire=encode_triangle_wire(e);v=decode_triangle_wire(wire,engine=engine);out[engine+'_ms']+=(perf_counter()-t)*1000
                        res[engine]=(e,wire,v)
                    assert res['scalar']==res['vectorized'] and np.array_equal(res['scalar'][2].vertices,res['vectorized'][2].vertices)
                    out['n']+=1
                local.append(out)
    return dict(rows=rows,local=local,caveat='Actual HKB typed fresh issue+cold pair and pure local codec; exact source and wire parity, same reads and bytes. No native effect.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
