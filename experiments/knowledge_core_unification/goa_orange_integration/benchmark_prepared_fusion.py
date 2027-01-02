"""G28 exact numerical preparation; live source checks fully charged."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from .test_overlap_fusion import fusion_world
from .overlap_fusion import fuse_overlap,prepare_fusion,fuse_prepared_overlap

def run():
    rows=[]
    for seed in (5231,5261,5279):
        for mode in ('complementary','near_parallel','parallel'):
            b,s,a,m,h,y=fusion_world(seed,mode);before=b.dumps()
            cfg=dict(max_residual=.02,max_condition=100.,rank_policy='truncate',overlap_errors=(.005,.005))
            start=perf_counter();p=prepare_fusion(b,a,m);setup=(perf_counter()-start)*1000;assert p.prepared
            direct=[];prepared=[];calls=0;exact=0
            for i in range(6):
                q=tuple(np.random.default_rng(seed+i).choice(h,6,replace=False).tolist())
                if i%2==0:
                    t=perf_counter();raw=fuse_overlap(b,a,m,q,**cfg);direct.append((perf_counter()-t)*1000)
                    t=perf_counter();fast=fuse_prepared_overlap(b,a,p.prepared,q,**cfg);prepared.append((perf_counter()-t)*1000)
                else:
                    t=perf_counter();fast=fuse_prepared_overlap(b,a,p.prepared,q,**cfg);prepared.append((perf_counter()-t)*1000)
                    t=perf_counter();raw=fuse_overlap(b,a,m,q,**cfg);direct.append((perf_counter()-t)*1000)
                assert raw==fast;calls+=raw.hkb_calls;exact+=len(q)
            assert b.dumps()==before
            # Setup must be paid even though no source cache is allowed.
            mean_d=float(np.mean(direct));mean_p=float(np.mean(prepared));saving=mean_d-mean_p
            rows.append(dict(seed=seed,mode=mode,exact=exact,setup_ms=setup,setup_calls=p.hkb_calls,direct_ms=direct,prepared_ms=prepared,query_calls=calls,query_calls_prepared=calls,combined_prepared_calls=calls+p.hkb_calls,amortized_speed=sum(direct)/(setup+sum(prepared)),break_even_reads=setup/saving if saving>0 else None))
    return dict(caveat='Actual HKB controlled fixture repeated same-owner numerical map qualification; all source checks preserved, no cross-call source cache, prepared setup charged and cold owner refuses, no semantic or energy claim.',summary=dict(panels=len(rows),exact_points=sum(r['exact']for r in rows),query_calls=sum(r['query_calls']for r in rows),setup_calls=sum(r['setup_calls']for r in rows),median_read_speed=median(median(r['direct_ms'])/median(r['prepared_ms'])for r in rows),median_amortized_speed=median(r['amortized_speed']for r in rows),median_break_even=median(r['break_even_reads']for r in rows if r['break_even_reads']is not None)),rows=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
