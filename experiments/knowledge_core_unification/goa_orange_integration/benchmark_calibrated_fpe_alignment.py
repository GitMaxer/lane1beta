"""Controlled HKB phase residual transfer with explicit held distribution shift."""
import json,time,statistics
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .test_calibrated_fpe_alignment import fixture,_model
from .calibrated_fpe_alignment import calibrate_fpe_residual,project_calibrated_fpe

def main():
    rows=[]
    for seed in (26801,26803,26807,26809,26811,26813):
        for d in (2,9):
            for planes in (32,128):
                for shift in (1.,4.):
                    b,s,a,bb,p,points=fixture(seed,d,planes,noise=.06,held_shift=shift)
                    f=_model(b,s,a,bb,p);assert f is not None
                    for n in (4,9,19):
                        initial=time.perf_counter();c=calibrate_fpe_residual(b,alignment=f,residual_pairs=p[9:9+n]);fit_ms=(time.perf_counter()-initial)*1000
                        count={k:0 for k in ('uncalibrated','naive_selection_cal','independent','full_circle')}
                        rad={k:[] for k in count};coord_miss={k:0 for k in count};all_info=0;projs=[];calls=0
                        for i in range(28,34):
                            t=time.perf_counter();x=project_calibrated_fpe(b,proof=c.proof,request=p[i].left,query_group=i,depths=(12,)*d)
                            projs.append((time.perf_counter()-t)*1000);calls+=x.source_calls
                            target=np.remainder(bb.matrix@(points[i][1]@_SIMPLEX).ravel()+bb.bias,1.)
                            dist=np.abs(np.remainder(np.asarray(x.source_projection.centers)-target+.5,1.)-.5)
                            r=np.asarray(x.source_projection.radii);naive=np.arcsin(min(1.,f.max_cal_error/2))/np.pi+1e-8
                            arms=dict(uncalibrated=r,naive_selection_cal=np.minimum(.5,r+naive),independent=np.array(x.target_candidate_radii),full_circle=np.full(len(r),.5))
                            for k,rr in arms.items():
                                count[k]+=int((dist<=rr+1e-9).all());coord_miss[k]+=int((dist>rr+1e-9).sum());rad[k].extend(rr)
                            all_info+=int(x.informative_planes==planes)
                        rows.append(dict(seed=seed,facets=d,planes=planes,shift=shift,residual_groups=n,rank=c.proof.order_rank,residual_radius=c.proof.radius,
                             qualified=c.status=='candidate_residual_envelope',coverage=count,coordinate_misses=coord_miss,
                             mean_radii={k:float(np.mean(v))for k,v in rad.items()},held=6,informative_held=all_info,qualification_reads=c.source_calls,
                             projection_reads=calls,qualification_ms=fit_ms,median_projection_ms=statistics.median(projs)))
    print(json.dumps({'rows':rows},indent=2))
if __name__=='__main__':main()
