"""Actual HKB generated observations, reference vs prepared exact wire."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .quantized_facet_wire import issue_current_precision
from .progressive_facet_wire import issue_progressive_receipt,verify_progressive_receipt
from .prepared_progressive_facet_wire import issue_prepared_progressive_receipt,verify_prepared_progressive_receipt


def inventory(d,count):
    left=d//2
    return tuple((i//2,)*left+((i+1)//2,)*(d-left)for i in range(1,count+1))


def run():
    rows=[]
    for seed in (35001,35009,35017):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(6))
            b=KnowledgeBody(f'n35-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')})
            refs=[]
            for name in names:
                point=rng.dirichlet([.5,.9,1.3],size=d)@_SIMPLEX
                for group in range(2):
                    b.write(witness('target',f'src:{name}',name,point.ravel(),f'{name}:{group}',labels=LABELS[:d],source=f'{name}:{group}'))
                p=packet('target',f'src:{name}');f=b.read(p);refs.append(FacetRequest(f.anchor,f.identity,p))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(x.packet for x in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for count in (2,8,16):
                lv=inventory(d,count);ref_times=[];new_times=[];wire_bytes=source_bytes=source_calls=0
                for j,request in enumerate(refs):
                    kw=dict(namespace=b._owner.namespace,spec=s,request=request)
                    def baseline():
                        t=perf_counter();a=issue_progressive_receipt(b,**kw,levels=lv);v=verify_progressive_receipt(cold,**kw,wire=a.wire)
                        ref_times.append((perf_counter()-t)*1000);return a,v
                    def candidate():
                        t=perf_counter();a=issue_prepared_progressive_receipt(b,**kw,levels=lv);v=verify_prepared_progressive_receipt(cold,**kw,wire=a.wire)
                        new_times.append((perf_counter()-t)*1000);return a,v
                    if j%2==0:a,va=baseline();p,vp=candidate()
                    else:p,vp=candidate();a,va=baseline()
                    # Exact stock G70 individual receipts, outside both timing regions.
                    separate=tuple(issue_current_precision(b,**kw,bits=k)for k in lv)
                    assert a==p==va[1]==vp[1] and a.receipts==separate
                    assert all(np.array_equal(x.lo,y.lo)and np.array_equal(x.hi,y.hi)for x,y in zip(va[0],vp[0]))
                    assert b.dumps()==raw and cold.dumps()==raw
                    wire_bytes+=len(a.wire);source_bytes+=a.source_bytes+va[1].source_bytes;source_calls+=a.source_calls+va[1].source_calls
                rows.append(dict(seed=seed,facets=d,prefixes=count,n=len(refs),reference_total_ms=sum(ref_times),
                                 prepared_total_ms=sum(new_times),reference_median_ms=median(ref_times),
                                 prepared_median_ms=median(new_times),wire_bytes_each=wire_bytes,
                                 source_bytes_each=source_bytes,source_calls_each=source_calls))
    return dict(rows=rows,exact_receipts=sum(x['n']*x['prefixes']for x in rows),
                caveat='Prepared vs stock G72, each one actual source read on issue and cold verify. G70 separate exact comparison excluded from timing. Same wire/source bytes; no memory RSS measurement, no native or semantic authority.')


if __name__=='__main__':print(json.dumps(run(),indent=2))
