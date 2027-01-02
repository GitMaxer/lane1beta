"""Controlled HKB-derived task score local round tradeoff, equal bit quota."""
import json,time,statistics
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .directed_score_bounds import PreparedDirectedScore
from .round_progressive_directed import round_progressive_read,replay_rounds
from .fast_directed_score_bounds import fast_bounds
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d);m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.001,.01,.1)).proof
            xm,xs,ym,ys=map(np.asarray,m.normalization);n=len(F)+len(C)
            for i in (0,1,4,5):
                j=i//4*4;q=((p[n+i][0]@_SIMPLEX).ravel()-xm)/xs;points=np.stack([z[1]for z in p[n+j:n+j+4]]);P=PreparedDirectedScore(m.model,q,ym,ys)
                dt=[]
                for _ in range(3):
                    t=time.perf_counter();scores=m.model.score(q[None],((points@_SIMPLEX).reshape(4,d*2)-ym)/ys,source_view=s[0].key,target_view=s[1].key)[0];dt.append((time.perf_counter()-t)*1000)
                winner=int(np.argmin(scores))
                for cap in (4,8):
                    t=time.perf_counter();bulk=tuple(triangular_envelope(z,np.full(d,cap,dtype=int),engine='vectorized')for z in points);v=fast_bounds(P,bulk);bulk_ms=(time.perf_counter()-t)*1000
                    a=int(np.argmin(v.upper));c=bool(v.upper[a]<min(l for k,l in enumerate(v.lower)if k!=a));assert not c or a==winner
                    rows.append(dict(seed=seed,facets=d,query=i,cap=cap,policy='fixed_bulk',round_width=0,certified=c,logical_bits=sum(v.logical_bits),round_wire_bytes=0,cell_wire_bytes=sum(len(encode_triangle_wire(z))for z in bulk),rounds=1,evaluations=4,elapsed_ms=bulk_ms,direct_ms=statistics.median(dt)))
                    for mode in ('fixed_uniform','fixed_query','adaptive'):
                        for width in (1,4,8,16):
                            t=time.perf_counter();r=round_progressive_read(P,points,budget_bits=2*4*d*cap,policy=mode,round_width=width,max_depth=12);ms=(time.perf_counter()-t)*1000
                            assert all(l<=v0<=h for l,v0,h in zip(r.lower,scores,r.upper))and(r.winner is None or r.winner==winner)
                            dd,cc,rr=replay_rounds(r.round_wire,4,d,max_depth=12);assert np.array_equal(dd,r.depths)and np.array_equal(cc,r.codes)and rr==r.rounds
                            rows.append(dict(seed=seed,facets=d,query=i,cap=cap,policy=mode,round_width=width,certified=r.winner is not None,logical_bits=r.logical_bits,round_wire_bytes=len(r.round_wire),cell_wire_bytes=r.final_wire_bytes,rounds=r.rounds,evaluations=r.evaluations,elapsed_ms=ms,direct_ms=statistics.median(dt)))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
