"""Fresh process per view; include actual authoritative Gate + raw storage."""
import json,sys,resource,tracemalloc
from pathlib import Path
from time import perf_counter
from .benchmark import make
from .adapter import Coordinator,common_wire
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_benchmark import key
from ..hkb.bound_world import report
from ..hkb.compact_batch import FactorCache
from ..hkb.joint import factual
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_public_interface_jan01.interface import BodyInterface

def mem():
    with open('/proc/self/status') as f:rss=int(next(l.split()[1]for l in f if l.startswith('VmRSS:')))
    current,peak=tracemalloc.get_traced_memory()
    return dict(rss_kib=rss,high_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,trace_current=current,trace_peak=peak)

def main(mode):
    b,states,places,receipts=make(21751,48,'mixed');keys=tuple(key(w,places[w])for w in states)
    tracemalloc.start();base=mem();t=perf_counter();raw=Memory.acquire(b,('sense',),seed=21751);interface=BodyInterface(raw,b)
    authority=mem()|dict(build_ms=(perf_counter()-t)*1e3,wire=common_wire(interface.gate,raw,interface.gate.issued.root))
    tracemalloc.reset_peak();t=perf_counter();co=None;cache=None
    if mode!='authority':
        co=Coordinator(interface,21751,400000,1000000,(mode,));cache=FactorCache(8<<20)if mode!='flat'else None
    build=mem()|dict(build_ms=(perf_counter()-t)*1e3,wire=co.views[mode].allocation()if co else authority['wire'])
    def batch(keys):
        if co:return co.views[mode].read_batch(keys,cache)
        g=interface.gate;assert g.issued.current();out=[]
        for k in keys:
            status,f=g.issued.memory.recover(k);truth=factual(b,_probe(k)).paired
            assert status=='recovered' and _same_field(f,truth);out.append((status,f))
        assert g.issued.current();return tuple(out)
    tracemalloc.reset_peak();t=perf_counter()
    for _ in range(2):
        for start in range(0,len(keys),16):assert all(s=='recovered'for s,f in batch(keys[start:start+16]))
    warm=mem()|dict(ms=(perf_counter()-t)*1e3,cache=cache.accounting()if cache else {})
    w='datum-0024';state={j:(p[1],p[2],p[0])for j,p in states[w].items()};ops=tuple(Write(report('obs-'+w,g,w,state,revision=1,place=places[w]),0)for g in ('red','blue'))
    tracemalloc.reset_peak();t=perf_counter()
    if co:co.write(ops);co.resume()
    else:assert interface.write(ops).status=='source_and_memory_current'
    refresh=mem()|dict(ms=(perf_counter()-t)*1e3,wire=co.views[mode].allocation()if co else common_wire(interface.gate,interface.gate.issued.memory,interface.gate.issued.root))
    k=key(w,places[w]);assert _same_field(batch((k,))[0][1],factual(b,_probe(k)).paired)
    tracemalloc.stop();result=dict(mode=mode,base=base,authority=authority,build=build,warm=warm,refresh=refresh)
    Path(__file__).with_name('memory_'+mode+'.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
if __name__=='__main__':main(sys.argv[1])
