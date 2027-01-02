"""Actual controlled HKB fixed cells and detached progressive producer payload."""
import json,time,statistics
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .current_directed_cell_ranking import rank_current_directed_cells
from .directed_score_bounds import PreparedDirectedScore
from .progressive_directed_cells import progressive_directed_read

def main():
    rows=[];pro=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d);m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.001,.01,.1)).proof
            xm,xs,ym,ys=map(np.asarray,m.normalization);n=len(F)+len(C)
            for i in (0,1,4,5):
                j=i//4*4;q=x[i];targets=y[j:j+4];t=time.perf_counter();direct=rank_current_contrastive(b,proof=m,query=q,candidates=targets);direct_ms=(time.perf_counter()-t)*1000
                true=direct.numeric_order[0];scores=np.asarray([z.distance for z in direct.rows]);query=((p[n+i][0]@_SIMPLEX).ravel()-xm)/xs;points=np.stack([z[1]for z in p[n+j:n+j+4]])
                prepared=PreparedDirectedScore(m.model,query,ym,ys)
                for depth in (0,2,4,8,12):
                    t=time.perf_counter();v=rank_current_directed_cells(b,proof=m,query=q,candidates=targets,depths=((depth,)*d,)*4);ms=(time.perf_counter()-t)*1000
                    assert v.source_calls==direct.source_calls and all(z.lower<=v0<=z.upper for z,v0 in zip(v.rows,scores))
                    assert v.numeric_winner is None or v.numeric_winner==true
                    rows.append(dict(seed=seed,facets=d,query=i,depth=depth,certified=v.numeric_winner is not None,box_certified=v.box_winner is not None,
                        possible=len(v.possible),logical_bits=v.logical_cell_bits,cell_wire_bytes=v.cell_wire_bytes,source_calls=v.source_calls,source_bytes=v.source_bytes,elapsed_ms=ms,direct_rank_ms=direct_ms))
                numeric_time=[]
                for _ in range(5):
                    t=time.perf_counter();z=m.model.score(query[None],((points@_SIMPLEX).reshape(4,d*2)-ym)/ys,source_view=s[0].key,target_view=s[1].key);numeric_time.append((time.perf_counter()-t)*1000)
                assert np.allclose(z[0],scores,rtol=0,atol=1e-10)
                for cap in (4,8):
                    for mode in ('fixed_uniform','fixed_query','adaptive'):
                        t=time.perf_counter();v=progressive_directed_read(prepared,points,budget_bits=2*4*d*cap,policy=mode,max_depth=12);ms=(time.perf_counter()-t)*1000
                        assert all(l<=v0<=h for l,h,v0 in zip(v.lower,v.upper,scores))and(v.winner is None or targets[v.winner].anchor==true)
                        pro.append(dict(seed=seed,facets=d,query=i,cap=cap,policy=mode,certified=v.winner is not None,possible=len(v.possible),
                               logical_bits=v.logical_bits,cell_wire_bytes=v.final_wire_bytes,refinement_bytes=len(v.refinement_records),evaluations=v.evaluations,elapsed_ms=ms,direct_score_ms=statistics.median(numeric_time)))
    print(json.dumps(dict(current=rows,progressive=pro),indent=2))
if __name__=='__main__':main()
