import gc,hashlib,time,resource,json,statistics,tracemalloc
from pathlib import Path
import numpy as np
from experiment27 import SCHEMA,SCOPE,DEV,HOLD
import experiment27_batch_qualification as opt
from transport_query_all import query_all as shared,query_all_reference as repeated,_ordinary
import sys
p=Path(sys.argv[1]);raw=(p/"rfc27-native.json").read_text()
assert hashlib.sha256(raw.encode()).hexdigest()=="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd"
official=json.loads((p/"rfc27-native-verified.json").read_text())
prefix=json.dumps(dict(schema=SCHEMA,scope=SCOPE),separators=(",",":"))[:-1]+',"owners":[';assert raw.startswith(prefix)
dec=json.JSONDecoder();pos=len(prefix);rows=[]
def benchmark(m,U):
    assert _ordinary(m,U)
    a=repeated(m,U);b=shared(m,U)
    assert all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes()for k in a)
    if len(U)==1:return b
    del a
    fns={"repeated":repeated,"shared":shared};times={k:[]for k in fns}
    for i in range(5):
      for k in (("repeated","shared") if i%2==0 else ("shared","repeated")):
        start=time.perf_counter_ns();y=fns[k](m,U);times[k].append((time.perf_counter_ns()-start)/1e6);del y
    med={k:statistics.median(v)for k,v in times.items()};rows.append(dict(seed=seed,queries=len(U),chart_state=m.bary.tolist(),
            full_maps=5,features=1536,median_ms=med,raw_ms=times,speedup=med["repeated"]/med["shared"]))
    return b
opt.query_all=benchmark
for i,seed in enumerate(DEV+HOLD):
    x,pos=dec.raw_decode(raw,pos);assert x["seed"]==seed
    r=opt.assess(x);assert r==official["rows"][i]
    del x,r;gc.collect()
    print(json.dumps(dict(seed=seed,official_full_report_exact=True,rows=len(rows),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    if i+1<len(DEV+HOLD):assert raw[pos]==',';pos+=1
assert raw[pos:]==']}'
print(json.dumps(dict(terminal="COMPLETE",scope="actual measured chart coefficients, offline five-map arithmetic only; not native time",rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
