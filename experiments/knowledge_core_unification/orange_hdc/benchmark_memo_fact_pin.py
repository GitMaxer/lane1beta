import json,sys,time
from pathlib import Path
from benchmark_prepared_fact_view import actual,synthetic
from strict_fact_view import StrictFactView,reg_pin,fact_pin
from memo_fact_pin import MemoStrictFactView,pins
def run(q,f,queries,kind,seed):
    t=time.perf_counter();a=StrictFactView.build(f,q);old_build=time.perf_counter()-t
    t=time.perf_counter();b=MemoStrictFactView.build(f,q);new_build=time.perf_counter()-t
    assert a.expected==b.expected==pins(f,q)==(reg_pin(f.sources),reg_pin(q),fact_pin(f))
    old=0.;new=0.;native=0.;count=0
    for i,r in enumerate(queries):
        t=time.perf_counter();ref=f._qualify(q,*r);native+=time.perf_counter()-t
        if i%2:
            t=time.perf_counter();x=b.qualify(*r);new+=time.perf_counter()-t;t=time.perf_counter();y=a.qualify(*r);old+=time.perf_counter()-t
        else:
            t=time.perf_counter();y=a.qualify(*r);old+=time.perf_counter()-t;t=time.perf_counter();x=b.qualify(*r);new+=time.perf_counter()-t
        assert x==y==ref;count+=1
    return dict(kind=kind,seed=seed,facts=len(f._obs),exact=count,old_build_s=old_build,new_build_s=new_build,original_native_s=native,strict_original_s=old,strict_memo_s=new,digest_equal=True)
if __name__=='__main__':
    dest=Path(sys.argv[1]);out=dict(status='in_progress',rows=[])
    def save():dest.write_text(json.dumps(out,indent=2)+'\n')
    out['rows'].append(run(*actual(),'actual_shared_panel',16101));save()
    for seed in(16101,16103):
     for n in(64,256,512):
      out['rows'].append(run(*synthetic(n,seed),'synthetic',seed));save()
    out['status']='complete';save()
