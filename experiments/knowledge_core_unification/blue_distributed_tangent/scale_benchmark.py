"""Scale actual HKB evidence and complete derived-storage accounting.
CPU only. Source journal and compressed cold journal are shown separately;
Python heap delta is tracemalloc estimate, not full process RSS attribution.
"""
import json,time,sys,resource,tracemalloc,gc
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.lattice import Field
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration,held
from .orthogonal import OrthoMemory
from .content import search
from .index_plan import IndexPlan

SEEDS=(10007,10009)
def measure_mem(f):
    gc.collect();tracemalloc.start()
    start=tracemalloc.get_traced_memory()[0];o=f();cur,peak=tracemalloc.get_traced_memory()
    tracemalloc.stop();return o,dict(allocated_delta_bytes=cur-start,peak_delta_bytes=peak-start)
def cue(state):return Field(tuple(sorted((i,l,p) for i,(l,p) in state.items())))
def panel(seed,width,n):
    chart=fit(calibration(seed),HOME,"sense");body,states,_=held(seed,n,.25)
    raw=len(body.dumps());cold=len(body.snapshot())
    t=time.perf_counter_ns();m=ManifoldMemory.acquire(body,("sense",),(chart,),width=width,seed=seed)
    t1=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();o=OrthoMemory.acquire(body,("sense",),width=width,seed=seed)
    t2=(time.perf_counter_ns()-t)/1e6
    _,mh=measure_mem(lambda:ManifoldMemory.acquire(body,("sense",),(chart,),width=width,seed=seed))
    _,oh=measure_mem(lambda:OrthoMemory.acquire(body,("sense",),width=width,seed=seed))
    a=m.allocation();r=o.allocation();am=sum(a[k] for k in ("payload","directory","chart_bytes","generation_and_epoch"))
    om=sum(r[k] for k in ("payload","directory","generation_and_epoch"))
    t=time.perf_counter_ns();plan=IndexPlan.compile(m,max_bytes=1<<20);build=(time.perf_counter_ns()-t)/1e6
    rng=np.random.default_rng(seed+width+n);rows=[]
    for who in rng.choice(list(states),12,replace=False):
        q=cue(states[who]);args=(m,HOME,"sense","agent","patient",q)
        t=time.perf_counter_ns();ref=search(*args,prune=False,reference=True,max_pages=256);rt=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();direct=search(*args,prune=False,max_pages=256);dt=(time.perf_counter_ns()-t)/1e6
        t=time.perf_counter_ns();indexed=search(*args,prune=False,index_plan=plan,max_pages=256);it=(time.perf_counter_ns()-t)/1e6
        aa={h.address:h.distance for h in ref.hits};bb={h.address:h.distance for h in indexed.hits}
        rows.append(dict(who=str(who),equal=(ref.status,ref.candidate,ref.tied)==(direct.status,direct.candidate,direct.tied)==(indexed.status,indexed.candidate,indexed.tied),
                         topk=set(aa)==set(bb),error=max([abs(aa[k]-bb[k]) for k in set(aa)&set(bb)] or [0.]),
                         ref_ms=rt,direct_ms=dt,index_ms=it,status=ref.status))
    return dict(seed=seed,width=width,n=n,source_journal_bytes=raw,cold_journal_bytes=cold,
                manifold=a,orthogonal=r,manifold_total=am,orthogonal_total=om,
                with_source_manifold=raw+am,with_source_orthogonal=raw+om,
                with_cold_manifold=cold+am,with_cold_orthogonal=cold+om,
                build_manifold_ms=t1,build_orthogonal_ms=t2,heap_manifold=mh,heap_orthogonal=oh,
                index_plan_bytes=plan.nbytes(),index_compile_ms=build,index_entries=len(plan.entries),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=rows)

def main(path):
    out=[]
    for seed in SEEDS:
        for width in (256,512):
            for n in (256,512,1024,1536):
                d=panel(seed,width,n);out.append(d);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                print(seed,width,n,d["manifold"]["pages"],d["source_journal_bytes"],d["manifold_total"],d["orthogonal_total"],sum(x["equal"] for x in d["rows"]),flush=True)
if __name__=="__main__":main(sys.argv[1])
