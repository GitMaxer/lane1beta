"""Synthetic component timing, exact same five RFC27 output maps."""
import time,statistics,resource,tracemalloc,json
from test_transport_query_all import model,bits,state_digest
from transport import *
from transport_query_all import query_all,query_all_reference

def run():
    rows=[]
    for seed in DEV+HOLD[:1]:
      for state in INTERIOR:
        m=model(seed,state);U=catalogue()
        for q in (2,32,len(U)):
            X=U[:q];a=query_all_reference(m,X);b=query_all(m,X)
            assert all(bits(a[k],b[k])for k in MODES)
            del a,b
            funcs={"reference":query_all_reference,"shared":query_all}
            before=state_digest(m);times={k:[]for k in funcs};peaks={}
            calls=30 if q<=32 else 5
            for i in range(7):
                for k in (("reference","shared") if i%2==0 else ("shared","reference")):
                    fn=funcs[k];t=time.perf_counter_ns()
                    for _ in range(calls):y=fn(m,X);del y
                    times[k].append((time.perf_counter_ns()-t)/calls/1e6)
            for k,fn in funcs.items():
                tracemalloc.start();y=fn(m,X);_,pk=tracemalloc.get_traced_memory();peaks[k]=pk;del y;tracemalloc.stop()
            assert state_digest(m)==before
            med={k:statistics.median(v)for k,v in times.items()}
            rows.append(dict(seed=seed,state=state,queries=q,features=1536,modes=5,
               output_bytes=q*1536*8*5,corner_calls_reference=13,corner_calls_shared=4,
               median_ms=med,raw_ms=times,python_numpy_tracemalloc_peak_bytes=peaks,
               speedup=med["reference"]/med["shared"],exact=True))
    print(json.dumps(dict(scope="synthetic exact source class component; not native",rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
if __name__=="__main__":run()
