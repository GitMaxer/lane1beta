"""Actual source-current compact phase image certificate vs full numeric payload."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_phase_image import PhaseBasis,issue_current_phase_pair,verify_current_phase_pair
from .current_phase_image_wire import phase_pair_wire,verify_phase_pair_wire,phase_pair_numeric_bytes,full_phase_pair_json

def run():
    rows=[]
    for seed in (25821,25823,25829):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g86-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[]
            for i,k in enumerate(names):
                p=rng.dirichlet([1,1,1],size=d);point=p@_SIMPLEX
                keep=np.arange(d)if i%2==0 else np.flatnonzero(rng.random(d)>.25)
                if not len(keep):keep=np.array([0])
                for g in range(2):b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{g}',labels=tuple(LABELS[j]for j in keep),source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for planes in (32,128,256):
                A=rng.normal(size=(planes,2*d))*.25/np.sqrt(d);a=PhaseBasis(A,np.zeros(planes));bb=PhaseBasis(A+rng.normal(size=A.shape)*.03/np.sqrt(d),np.full(planes,.02))
                for depth in (3,6):
                    out=dict(seed=seed,facets=d,planes=planes,depth=depth,n=0,basis_bytes=a.matrix.nbytes+a.bias.nbytes+bb.matrix.nbytes+bb.bias.nbytes,
                        compact_bytes=0,full_json_bytes=0,full_numeric_lower_reference_bytes=0,source_bytes=0,source_calls_per_arm=0,issue_ms=0.,compact_verify_ms=0.,object_verify_ms=0.)
                    for i,request in enumerate(refs):
                        k=np.full(d,depth);kw=dict(namespace=b._owner.namespace,spec=s,request=request,basis_a=a,basis_b=bb)
                        t=perf_counter();r=issue_current_phase_pair(b,**kw,depths=k,ratio=(3,2));wire=phase_pair_wire(r);out['issue_ms']+=(perf_counter()-t)*1000
                        def compact():
                            t=perf_counter();x=verify_phase_pair_wire(cold,**kw,wire=wire,expected_ratio=(3,2),expected_depths=k);out['compact_verify_ms']+=(perf_counter()-t)*1000;return x
                        def obj():
                            t=perf_counter();x=verify_current_phase_pair(cold,**kw,receipt=r);out['object_verify_ms']+=(perf_counter()-t)*1000;return x
                        if i%2:q=obj();x=compact()
                        else:x=compact();q=obj()
                        assert x==q==r and b.dumps()==raw
                        out['n']+=1;out['compact_bytes']+=len(wire);out['full_json_bytes']+=len(full_phase_pair_json(r))
                        out['full_numeric_lower_reference_bytes']+=len(wire)-len(r.cell_packet)+phase_pair_numeric_bytes(r)
                        out['source_bytes']+=r.source_bytes+x.source_bytes;out['source_calls_per_arm']+=r.source_calls+x.source_calls
                    rows.append(out)
    return dict(rows=rows,caveat='Actual typed HKB current issue and cold reissue, generated source observations. Compact phase wire reconstructs derived intervals from same current cell and supplied explicit basis. Full numeric reference same provenance minus cell packet plus raw binary float64 arrays. Basis stored separately and charged; no source read or native savings.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
