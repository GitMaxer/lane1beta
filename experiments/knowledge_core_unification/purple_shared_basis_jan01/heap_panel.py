"""Fresh process per actual carrier, source+numeric/cache and working peak."""
import json,sys,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from .lattice_benchmark import Arm,MODES,check
from .world import operations
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_compact_sole_jan01.heap_probe import proc,retained
def run(mode):
    gc.collect();tracemalloc.start();base=proc();a=Arm(mode,23751,48,'correlated');a.g.combined_budget=1<<20
    def snap():
        gc.collect();m=proc();return m|dict(allocation=a.allocation())
    cold=snap();tracemalloc.reset_peak();keys=tuple(key(w,a.p[w])for w in a.f);truth={k:factual(a.body,_probe(k)).paired for k in keys};t=perf_counter();p=n=0
    for _ in range(2):
        for i in range(0,len(keys),16):x,y=check(keys[i:i+16],a.read(keys[i:i+16]),truth);p+=x;n+=y
    warm=snap();read_ms=(perf_counter()-t)*1e3;tracemalloc.reset_peak();t=perf_counter();updates=[]
    for _,op in operations(a.f,a.p,a.r,'correlated')[:3]:updates.append(a.update(op))
    truth={k:factual(a.body,_probe(k)).paired for k in keys if factual(a.body,_probe(k)).paired.rows};pa,na=check(keys,a.read(keys),truth);refresh=snap();refresh_ms=(perf_counter()-t)*1e3;tracemalloc.stop()
    return dict(mode=mode,seed=23751,base=base,cold=cold,warm=warm,refresh=refresh,positive=p,negative=n,final_positive=pa,final_negative=na,build_ms=a.build_ms,read_trace_ms=read_ms,refresh_trace_ms=refresh_ms,updates=updates)
if __name__=='__main__':
    mode=sys.argv[1];r=run(mode);Path(__file__).with_name('heap_'+mode+'.json').write_text(json.dumps(r,indent=2)+'\n');print(mode,r['warm']['allocation']['heap']['model_bytes'],r['warm']['rss_kib'],r['warm']['trace_peak'],r['final_positive'],r['final_negative'],flush=True)
