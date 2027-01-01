"""Independent fresh process memory accounting per layout arm."""
from pathlib import Path
from time import perf_counter
import gc,json,sys,tracemalloc
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_compact_sole_jan01.heap_probe import retained,proc
from .benchmark import Arm,mutations,check

def main(mode,regime):
    n=36 if regime=='mixed'else 18;seed=22401 if regime=='mixed'else 22403
    gc.collect();tracemalloc.start();base=proc();t=perf_counter();a=Arm(mode,seed,n,regime);build_ms=(perf_counter()-t)*1e3;gc.collect()
    def snap():return proc()|dict(heap=retained(a.gate,a.cache),allocation=a.gate.allocation(),cache=a.cache.accounting()if a.cache else {},planner=a.gate.geometry.accounting()if mode=='adaptive'else {})
    cold=snap()|dict(ms=build_ms);keys=tuple(key(w,a.places[w])for w in a.states)
    def workload():
        truth={k:factual(a.body,_probe(k)).paired for k in keys};t=perf_counter()
        for _ in range(3):
            for i in range(0,len(keys),16):check(keys[i:i+16],a.read(keys[i:i+16]),truth)
        return (perf_counter()-t)*1e3
    tracemalloc.reset_peak();warm_ms=workload();gc.collect();warm=snap()|dict(ms=warm_ms)
    ops,_=mutations(a,n,seed);tracemalloc.reset_peak();t=perf_counter();updates=[a.update(op)for _,op in ops[:3]];refresh_ms=(perf_counter()-t)*1e3;reload_ms=workload();gc.collect();after=snap()|dict(ms=refresh_ms,reload_ms=reload_ms,updates=updates)
    assert all(x['heap']['raw_m']==x['heap']['raw_pages']==0 and x['heap']['compact_m']==1 for x in (cold,warm,after))
    tracemalloc.stop();r=dict(mode=mode,regime=regime,base=base,cold=cold,warm=warm,refresh=after)
    Path(__file__).with_name(f'memory_{regime}_{mode}.json').write_text(json.dumps(r,indent=2)+'\n');print(mode,regime,[(k,r[k]['rss_kib'],r[k]['heap']['model_bytes'],r[k]['trace_peak'])for k in ('cold','warm','refresh')],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
