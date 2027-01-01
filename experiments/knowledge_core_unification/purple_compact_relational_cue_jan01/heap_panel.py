"""Fresh process retained and peak RSS under actual staged cue retrieval."""
import sys,json,gc,tracemalloc
from time import perf_counter
from pathlib import Path
from .benchmark import setup
from .world import panel
from .staged import MaskAll,Staged
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_sole_jan01.heap_probe import proc,retained
def run(mode):
    gc.collect();tracemalloc.start();base=proc();g,f,p,r,c,build=setup(23211,64,'mixed',mode.startswith('flat'));g.combined_budget=1<<20
    if mode=='geo_signal':c=WalshCache(1408<<10,0,32<<20,backend='numpy')
    st=Staged(g.issued,c,True)if mode=='geo_signal'else MaskAll(g.issued,c)
    def snap():
        gc.collect();v=proc();return v|dict(heap=retained(g,c,st),allocation=g.allocation(),cache=c.accounting()if c else{},pair=st.screen.pairs.accounting()if mode=='geo_signal'else{})
    cold=snap();tracemalloc.reset_peak();qs=panel(23211,f,p,64,True);out=[];t=perf_counter()
    for i in range(0,len(qs),8):out.extend(st.batch(tuple(q for _,q,_ in qs[i:i+8]),'relative',.02,.01))
    elapsed=(perf_counter()-t)*1e3;warm=snap();tracemalloc.stop()
    assert all(not x.execution_permitted and x.source_seal==g.issued.source_seal for x in out)
    return dict(mode=mode,seed=23211,build_ms=build,trace_ms=elapsed,base=base,cold=cold,warm=warm,candidates=[x.candidate for x in out],decoded=sum(x.decoded for x in out),eligible=sum(x.eligible for x in out))
if __name__=='__main__':
    mode=sys.argv[1];r=run(mode);Path(__file__).with_name('heap_'+mode+'.json').write_text(json.dumps(r,indent=2)+'\n');print(mode,r['warm']['heap']['model_bytes'],r['warm']['rss_kib'],r['warm']['trace_peak'],r['decoded'],r['eligible'],flush=True)
