"""G27 stable partial rank recovery and conditional uncertainty audit."""
from statistics import median
import json
import numpy as np
from ..goa_orange.cross_space_ranked import project_ranked_current
from .test_overlap_fusion import fusion_world
from .overlap_fusion import fuse_overlap

def run():
    rows=[]
    for seed in (5101,5113,5147,5167,5179,5209):
        for mode,shift in (('complementary',0.),('parallel',0.),('near_parallel',0.),('parallel',.05),('complementary',.05),('near_parallel',.05)):
            b,s,a,m,h,y=fusion_world(seed,mode,shift)
            strict=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.,overlap_errors=(.005,.005))
            stable=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.,rank_policy='truncate',overlap_errors=(.005,.005))
            # Diagnostic true per-map errors measured only after rank decisions.
            audits=[project_ranked_current(b,a,z,h)for z in m]
            counts={}
            for i,(r,t,x)in enumerate(zip(strict.points,stable.points,y,strict=True)):
                cond=all(np.linalg.norm(np.asarray(q.points[i].overlap_coordinates)-np.asarray(q.points[i].target_basis)@(x-np.asarray(q.points[i].target_origin)))<=.005+1e-12 for q in audits)
                error=None if not t.coordinates else float(np.linalg.norm(np.asarray(t.coordinates)-np.asarray(t.basis)@x))
                rows.append(dict(seed=seed,mode=mode,shift=shift,strict=r.status,stable=t.status,unknown_rank=t.unknown_rank,condition=t.condition,residual=t.residual,error=error,bound=t.conditional_error_bound,assumptions_met=cond,bound_covered=None if error is None else error<=t.conditional_error_bound))
    summary={}
    for mode,shift in (('complementary',0.),('parallel',0.),('near_parallel',0.),('parallel',.05),('complementary',.05),('near_parallel',.05)):
        rr=[r for r in rows if (r['mode'],r['shift'])==(mode,shift)];ad=[r for r in rr if r['error']is not None]
        summary[f'{mode}/{shift}']=dict(queries=len(rr),strict_admitted=sum(r['strict']=='conditional_fused_overlap'for r in rr),stable_admitted=len(ad),unknown_ranks=sorted(set(r['unknown_rank']for r in ad)),assumptions_met=sum(r['assumptions_met']for r in ad),covered=sum(r['bound_covered']for r in ad),covered_given_assumptions=sum(r['bound_covered']and r['assumptions_met']for r in ad),median_error=median(r['error']for r in ad)if ad else None,median_bound=median(r['bound']for r in ad)if ad else None)
    return dict(caveat='Controlled actual HKB API, numerical conditional bound given explicit per-map epsilon .005 scenarios; cannot infer true held epsilon from CAL. Truncation policy keeps stable row space and rejects residual; unknown complement untouched.',summary=summary,rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
