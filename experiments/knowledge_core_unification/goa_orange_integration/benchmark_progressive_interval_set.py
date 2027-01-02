"""Current calibrated exact set ref, local progressive interval lift benchmark."""
import json,time,statistics
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .directed_score_bounds import PreparedDirectedScore
from .fast_directed_score_bounds import fast_bounds
from .progressive_interval_set import progressive_calibrated_read
from .round_progressive_directed import round_progressive_read,replay_rounds
from .interval_candidate_set import lift_candidate_set
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire

def main():
    rows=[]
    for seed in (27301,27303,27307):
        for d in (2,4,8):
            b,s,F,C,x,y,p=fixture(seed,d,groups=20);m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.001,.01,.1)).proof
            xm,xs,ym,ys=map(np.asarray,m.normalization);n=18*4
            for mode in ('rank','gap','normalized_gap'):
                cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode=mode,engine='union').proof
                for i in (0,1,4,5):
                    j=i//4*4;q=x[i];targets=y[j:j+4];group=18+i//4;c=tuple(v.anchor for v in targets)
                    exact=project_current_contrastive_set(b,proof=cal,query=q,candidates=targets,query_group=group,engine='union')
                    source=((p[n+i][0]@_SIMPLEX).ravel()-xm)/xs;points=np.stack([z[1]for z in p[n+j:n+j+4]]);prepared=PreparedDirectedScore(m.model,source,ym,ys)
                    for cap in (4,8):
                        t=time.perf_counter();cells=tuple(triangular_envelope(z,np.full(d,cap,dtype=int),engine='vectorized')for z in points);v=fast_bounds(prepared,cells)
                        z=lift_candidate_set(cal.calibration,candidates=c,lower=v.lower,upper=v.upper);ms=(time.perf_counter()-t)*1000
                        assert set(z.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(z.possible)
                        rows.append(dict(seed=seed,facets=d,mode=mode,query=i,cap=cap,policy='fixed_bulk',exact_size=len(exact.candidates),converged=z.exact_numeric_set,possible=len(z.possible),guaranteed=len(z.guaranteed_numeric_inclusion),
                            logical_bits=sum(v.logical_bits),record_bytes=0,cell_wire_bytes=sum(len(encode_triangle_wire(q))for q in cells),elapsed_ms=ms,rounds=1,evaluations=4))
                        t=time.perf_counter();v=round_progressive_read(prepared,points,budget_bits=2*4*d*cap,round_width=8,max_depth=12,policy='adaptive')
                        z=lift_candidate_set(cal.calibration,candidates=c,lower=v.lower,upper=v.upper);ms=(time.perf_counter()-t)*1000
                        assert set(z.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(z.possible)
                        rows.append(dict(seed=seed,facets=d,mode=mode,query=i,cap=cap,policy='top1_adaptive',exact_size=len(exact.candidates),converged=z.exact_numeric_set,possible=len(z.possible),guaranteed=len(z.guaranteed_numeric_inclusion),
                            logical_bits=v.logical_bits,record_bytes=len(v.round_wire),cell_wire_bytes=v.final_wire_bytes,elapsed_ms=ms,rounds=v.rounds,evaluations=v.evaluations))
                        for policy in ('adaptive','fixed_uniform','fixed_query'):
                            t=time.perf_counter();z=progressive_calibrated_read(prepared,cal.calibration,candidates=c,points=points,budget_bits=2*4*d*cap,round_width=8,max_depth=12,policy=policy);ms=(time.perf_counter()-t)*1000
                            assert set(z.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(z.possible)
                            if z.exact_numeric_set:assert z.possible==exact.candidates
                            dd,cc,rr=replay_rounds(z.round_wire,4,d,max_depth=12);assert np.array_equal(dd,z.depths)and np.array_equal(cc,z.codes)and rr==z.rounds
                            rows.append(dict(seed=seed,facets=d,mode=mode,query=i,cap=cap,policy=policy,exact_size=len(exact.candidates),converged=z.exact_numeric_set,possible=len(z.possible),guaranteed=len(z.guaranteed_numeric_inclusion),
                                logical_bits=z.logical_bits,record_bytes=len(z.round_wire),cell_wire_bytes=z.final_wire_bytes,elapsed_ms=ms,rounds=z.rounds,evaluations=z.evaluations))
            print(seed,d,file=__import__('sys').stderr,flush=True)
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
