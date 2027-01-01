import json,sys,time
from pathlib import Path
from benchmark_prepared_fact_view import actual,synthetic
from strict_fact_view import StrictFactView
def run(q,f,queries,kind,seed):
    t=time.perf_counter();w=StrictFactView.build(f,q);build=time.perf_counter()-t;n=0;native=0.;strict=0.;view=0.
    for a,b,op in queries:
        t=time.perf_counter();ref=f._qualify(q,a,b,op);native+=time.perf_counter()-t
        t=time.perf_counter();fast=w.view.qualify(a,b,op);view+=time.perf_counter()-t
        t=time.perf_counter();got=w.qualify(a,b,op);strict+=time.perf_counter()-t
        assert got==ref==fast;n+=1
    return dict(kind=kind,seed=seed,facts=len(f._obs),queries=n,exact=n,build_s=build,native_s=native,strict_s=strict,view_s=view)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=dict(status='in_progress',rows=[])
    def save():dest.write_text(json.dumps(out,indent=2)+'\n')
    out['rows'].append(run(*actual(),'actual_shared_panel',16001));save()
    for seed in(16001,16003):
     for n in(64,256,512):
      out['rows'].append(run(*synthetic(n,seed),'synthetic',seed));save()
    out['status']='complete';save()
