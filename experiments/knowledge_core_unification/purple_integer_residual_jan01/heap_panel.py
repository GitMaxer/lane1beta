"""Fresh process actual source+numeric+cache/peak costs, independent worlds."""
import json,sys,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from .fast_benchmark import Arm,MODES,check
from ..purple_shared_basis_jan01.world import operations
from ..hkb.hybrid_benchmark import key
from ..hkb.superposition import _probe
from ..hkb.joint import factual
from ..purple_compact_sole_jan01.heap_probe import proc
def run(mode,regime):
    seed=24051 if regime=='correlated'else 24053
    gc.collect();tracemalloc.start();base=proc();a=Arm(mode,seed,48,regime);a.g.combined_budget=1<<20
    def snap():
        gc.collect();m=proc();return m|dict(allocation=a.allocation())
    cold=snap();tracemalloc.reset_peak();keys=tuple(key(w,a.p[w])for w in a.f);truth={k:factual(a.body,_probe(k)).paired for k in keys};t=perf_counter();p=n=0
    for _ in range(2):
        for i in range(0,len(keys),16):x,y=check(keys[i:i+16],a.read(keys[i:i+16]),truth);p+=x;n+=y
    warm=snap();read_ms=(perf_counter()-t)*1e3;tracemalloc.reset_peak();t=perf_counter();updates=[]
    for _,op in operations(a.f,a.p,a.r,regime)[:3]:updates.append(a.update(op))
    truth={k:factual(a.body,_probe(k)).paired for k in keys if factual(a.body,_probe(k)).paired.rows};pa,na=check(keys,a.read(keys),truth);refresh=snap();refresh_ms=(perf_counter()-t)*1e3;tracemalloc.stop()
    return dict(mode=mode,seed=seed,regime=regime,base=base,cold=cold,warm=warm,refresh=refresh,positive=p,negative=n,final_positive=pa,final_negative=na,build_ms=a.build_ms,read_trace_ms=read_ms,refresh_trace_ms=refresh_ms,updates=updates)
if __name__=='__main__':
    mode,regime=sys.argv[1:3];r=run(mode,regime);Path(__file__).with_name('heap_'+regime+'_'+mode+'.json').write_text(json.dumps(r,indent=2)+'\n');print(regime,mode,r['warm']['allocation']['heap']['model_bytes'],r['warm']['rss_kib'],r['warm']['trace_peak'],r['warm']['allocation']['cache'].get('bytes',0),r['final_positive'],r['final_negative'],flush=True)
