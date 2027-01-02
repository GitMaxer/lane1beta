"""Actual source-current task refinement and exact current fixed/direct controls."""
import json,time,statistics
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive,rank_current_contrastive
from .current_directed_cell_ranking import rank_current_directed_cells
from .current_progressive_directed import rank_current_progressive_directed
def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d);m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C,mode='cross_full',regs=(.001,.01,.1)).proof
            for i in (0,1,4,5):
                j=i//4*4;q=x[i];targets=y[j:j+4];t=time.perf_counter();direct=rank_current_contrastive(b,proof=m,query=q,candidates=targets);direct_ms=(time.perf_counter()-t)*1000
                true=direct.numeric_order[0];scores=[z.distance for z in direct.rows]
                for cap in (4,8):
                    t=time.perf_counter();fixed=rank_current_directed_cells(b,proof=m,query=q,candidates=targets,depths=((cap,)*d,)*4);ms=(time.perf_counter()-t)*1000
                    assert fixed.source_calls==direct.source_calls and fixed.source_bytes==direct.source_bytes
                    rows.append(dict(seed=seed,facets=d,query=i,cap=cap,policy='fixed_bulk',width=0,certified=fixed.numeric_winner is not None,logical_bits=fixed.logical_cell_bits,cell_wire_bytes=fixed.cell_wire_bytes,
                        command_bytes=0,source_calls=fixed.source_calls,source_bytes=fixed.source_bytes,elapsed_ms=ms,direct_rank_ms=direct_ms))
                    for width in (8,16):
                        t=time.perf_counter();v=rank_current_progressive_directed(b,proof=m,query=q,candidates=targets,budget_bits=2*4*d*cap,round_width=width);ms=(time.perf_counter()-t)*1000
                        assert v.source_calls==direct.source_calls and v.source_bytes==direct.source_bytes and all(z.lower<=v0<=z.upper for z,v0 in zip(v.rows,scores))
                        assert v.numeric_winner is None or v.numeric_winner==true
                        rows.append(dict(seed=seed,facets=d,query=i,cap=cap,policy='adaptive',width=width,certified=v.numeric_winner is not None,logical_bits=v.logical_cell_bits,cell_wire_bytes=v.cell_wire_bytes,
                            command_bytes=len(v.refinement_records),source_calls=v.source_calls,source_bytes=v.source_bytes,elapsed_ms=ms,direct_rank_ms=direct_ms))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
