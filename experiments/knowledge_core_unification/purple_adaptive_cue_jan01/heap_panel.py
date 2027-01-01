"""Fresh process actual source+expert cue working set and RSS."""
import sys,json,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from .benchmark import setup
from .metric import Search,decide
from .world import panel
from ..purple_compact_sole_jan01.heap_probe import proc,retained
P=Path(__file__).parent
def run(mode):
    gc.collect();tracemalloc.start();base=proc();g,f,p,r,a,c,build=setup(23513,48,'mixed',.45,mode=='flat');g.combined_budget=1<<20
    policy=json.loads((P/'frozen.json').read_text())['policies']['identifiable']['adaptive']['params'];search=Search(g.issued,c)
    def snap():
        gc.collect();m=proc();return m|dict(heap=retained(g,c,search),allocation=g.allocation(),cache=c.accounting()if c else{})
    cold=snap();tracemalloc.reset_peak();qs=panel(23513,f,p,a,48,True);results=[];t=perf_counter();eligible=0
    for i in range(0,len(qs),8):
        fs=search.batch(tuple(q for _,q,_,_ in qs[i:i+8]))
        for z in fs:results.append(decide(z.rows,'adaptive',policy)[0]);eligible+=len(z.rows)
        del fs,z
    elapsed=(perf_counter()-t)*1e3;warm=snap();tracemalloc.stop()
    return dict(mode=mode,seed=23513,build_ms=build,trace_ms=elapsed,base=base,cold=cold,warm=warm,candidates=results,eligible=eligible)
if __name__=='__main__':
    mode=sys.argv[1];r=run(mode);(P/('heap_'+mode+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(mode,r['warm']['heap']['model_bytes'],r['warm']['rss_kib'],r['warm']['trace_peak'],r['eligible'],sum(x is not None for x in r['candidates']),flush=True)
