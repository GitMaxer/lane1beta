"""Fresh process per mode: include construction, planner and read cache costs."""
import json
import sys
import resource
import tracemalloc
from pathlib import Path
from time import perf_counter
from .compact_batch_benchmark import make,FlatTracked,FlatAddress,StockReader
from .compact_batch import SourceTracker,CompactGeneration,FactorCache
from .superposition import Memory
from .hybrid_benchmark import key

def rss():
    with open('/proc/self/status') as f:
        return int(next(l.split()[1] for l in f if l.startswith('VmRSS:')))
def main(mode):
    body,states,places,_=make(21501,48,'mixed');keys=tuple(key(w,places[w])for w in states);tracker=SourceTracker(body)
    base=rss();high0=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start();t=perf_counter();fc=None
    if mode.startswith('compact'):
        model=CompactGeneration.acquire(tracker,('sense',),21501,300000,600000)
        if mode!='compact_none':fc=FactorCache((1 if mode=='compact_1m' else 8)<<20)
        read=lambda keys:model.read_batch(keys,fc)
    elif mode=='packed_flat_delta':
        model=FlatTracked(tracker,21501);read=model.read_batch
    elif mode=='packed_flat_grouped':
        model=CompactGeneration.acquire(tracker,('sense',),21501,300000,600000,'flat');read=model.read_batch
    elif mode=='stock':
        model=StockReader(Memory.acquire(body,('sense',),width=256,seed=21501),True);read=model.read_batch
    else:raise ValueError(mode)
    build_ms=(perf_counter()-t)*1e3;current,peak=tracemalloc.get_traced_memory();build_rss=rss();build_high=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.reset_peak();t=perf_counter()
    for _ in range(2):
        for i in range(0,len(keys),16):assert all(s=='recovered' for s,f in read(keys[i:i+16]))
    read_ms=(perf_counter()-t)*1e3;read_current,read_peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    alloc=model.allocation();result=dict(mode=mode,base_rss_kib=base,base_high_kib=high0,build_rss_kib=build_rss,build_high_kib=build_high,build_trace_current=current,build_trace_peak=peak,build_ms_traced=build_ms,read_ms_traced=read_ms,read_trace_current=read_current,read_trace_peak=read_peak,final_rss_kib=rss(),final_high_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,allocation=alloc,cache=fc.accounting()if fc else {},planner=model._layout_cache.accounting()if hasattr(model,'_layout_cache')else {})
    path=Path(__file__).with_name('compact_batch_memory_'+mode+'.json');path.write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':main(sys.argv[1])
