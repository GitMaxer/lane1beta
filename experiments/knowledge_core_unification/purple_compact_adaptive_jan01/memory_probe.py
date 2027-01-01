"""Fresh process per decoder/cache; source+sole M+selector+factor heap and RSS."""
import sys,json,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from hashlib import sha256
from ..hkb.hybrid_benchmark import key
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.heap_probe import retained,proc
from ..purple_compact_walsh_jan01.benchmark import make,ops,mutate
from .decoder import CostModel
from .benchmark import create_arms,bind,schedule,MODE_PATH

def main(mode,regime):
    n=48 if regime=='mixed'else 24;seed=22061 if regime=='mixed'else 22063
    raw=MODE_PATH.read_bytes();model=CostModel.parse(json.loads(raw));h=sha256(raw).hexdigest()
    gc.collect();tracemalloc.start();base=proc();t=perf_counter()
    b,states,places,receipts=make(seed,n,regime);ids=[w for w in states if w!='duplicate']
    flat=mode=='packed_flat';g=CompactGate(b,CodecPolicy(('sense',),seed,'flat'if flat else 'compact','direct'if flat else 'context',n*4096+65536,0 if flat else 1<<20,0 if flat else 128<<10),2**30)
    c=create_arms(model)[mode];keys=tuple(key(w,places[w])for w in states)
    compact=g if not flat else None
    read,propose=bind(mode,c,compact,g if flat else None);build_ms=(perf_counter()-t)*1e3
    gc.collect();cold=proc()|dict(build_and_bind_ms=build_ms,heap=retained(g,c),wire=g.allocation(),cache=c.accounting()if c else {})
    tracemalloc.reset_peak();t=perf_counter()
    for regime2 in ('uniform','hot','alternating'):
        for batch in schedule(keys,g.issued.memory,seed,regime2,24):assert all(s=='recovered'for s,f in read(batch))
    warm_ms=(perf_counter()-t)*1e3;gc.collect();warm=proc()|dict(read_ms=warm_ms,heap=retained(g,c),wire=g.allocation(),cache=c.accounting()if c else {})
    tracemalloc.reset_peak();t=perf_counter();metrics=mutate(g,ops('mask_growth',states,places,receipts,ids));refresh_ms=(perf_counter()-t)*1e3
    t=perf_counter();read,propose=bind(mode,c,g if not flat else None,g if flat else None)
    for batch in schedule(keys,g.issued.memory,seed+1,'opposite',24):assert all(s=='recovered'for s,f in read(batch))
    reload_ms=(perf_counter()-t)*1e3;gc.collect();after=proc()|dict(refresh_ms=refresh_ms,reload_ms=reload_ms,heap=retained(g,c),wire=g.allocation(),cache=c.accounting()if c else {},metrics=metrics)
    assert after['heap']['raw_m']==after['heap']['raw_pages']==0 and sha256(MODE_PATH.read_bytes()).hexdigest()==h
    tracemalloc.stop();r=dict(mode=mode,regime=regime,model_sha256=h,base=base,cold=cold,warm=warm,refresh=after)
    Path(__file__).with_name('memory_'+regime+'_'+mode+'.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
